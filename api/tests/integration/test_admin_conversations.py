"""GET /api/admin/conversations and /{id} on a real database, as a signed-in admin."""

import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import create_engine
from app.main import create_app
from app.modules.auth import AdminSessionRecord, GitHubUser, start_session
from app.modules.conversations import ConversationRecord
from app.modules.embeddings import FakeEmbedder
from app.modules.feedback import AnswerFeedbackRecord, Rating
from app.modules.ingestion import EMBEDDING_DIMENSIONS
from app.modules.llm import DEFAULT_MODEL
from app.modules.telemetry import LLMRequestRecord, RequestStatus

pytestmark = pytest.mark.integration

ADMIN = GitHubUser(id=1234, login="jane-doe")
# Far in the future: the test's conversations come first in the newest-first list, ahead of
# rows other tests may have left
FUTURE = datetime(2100, 1, 1, tzinfo=UTC)


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    yield maker
    async with maker() as session, session.begin():
        # Questions first (their conversation link would only be set to NULL), then the rest
        await session.execute(delete(LLMRequestRecord).where(LLMRequestRecord.created_at >= FUTURE))
        await session.execute(
            delete(ConversationRecord).where(ConversationRecord.created_at >= FUTURE)
        )
        await session.execute(delete(AdminSessionRecord))
    await engine.dispose()


@asynccontextmanager
async def client_for(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], *, signed_in: bool = True
) -> AsyncGenerator[AsyncClient]:
    app = create_app(
        Settings(
            environment="test",
            database_url=database_url,
            anthropic_api_key=None,
            github_client_id=None,
            github_client_secret=None,
            admin_github_ids=frozenset({ADMIN.id}),
        ),
        embedder=FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client,
    ):
        if signed_in:
            # A session straight in the database: the sign-in flow has its own tests
            async with sessionmaker() as session, session.begin():
                token = await start_session(session, ADMIN, datetime.now(UTC))
            client.cookies.set("admin_session", token)
        yield client


async def add_conversation(
    sessionmaker: async_sessionmaker[AsyncSession],
    created_at: datetime,
    questions: list[tuple[str, str, Rating | None]],
) -> uuid.UUID:
    """A conversation with (question, cost, rating) rows, a second apart; returns its id."""
    async with sessionmaker() as session, session.begin():
        conversation = ConversationRecord(created_at=created_at, last_message_at=created_at)
        session.add(conversation)
        await session.flush()
        for offset, (question, cost, rating) in enumerate(questions):
            public_id = uuid.uuid4()
            session.add(
                LLMRequestRecord(
                    public_id=public_id,
                    created_at=created_at + timedelta(seconds=offset),
                    conversation_id=conversation.id,
                    question=question,
                    model=DEFAULT_MODEL,
                    status=RequestStatus.OK,
                    stop_reason="end_turn",
                    error=None,
                    input_tokens=1000,
                    output_tokens=50,
                    cache_read_input_tokens=0,
                    cache_write_5m_input_tokens=0,
                    cache_write_1h_input_tokens=0,
                    cost_usd=Decimal(cost),
                    time_to_first_token_ms=300,
                    duration_ms=1200,
                    answer=f"Answer to: {question}",
                    retrieved=[
                        {
                            "chunk_id": 7,
                            "document_path": "cv.md",
                            "heading_path": ["Jane Doe", "Experience"],
                            "score": 0.81,
                            "pinned": False,
                        }
                    ],
                    sources=[
                        {
                            "chunk_id": 7,
                            "document_path": "cv.md",
                            "heading_path": ["Jane Doe", "Experience"],
                        }
                    ],
                )
            )
            if rating is not None:
                await session.flush()
                session.add(AnswerFeedbackRecord(request_id=public_id, rating=rating.value))
        await session.flush()
        await session.refresh(conversation, ["public_id"])
        return conversation.public_id


# Access


@pytest.mark.parametrize(
    "path", ["/api/admin/conversations", f"/api/admin/conversations/{uuid.uuid4()}"]
)
async def test_admin_endpoints_need_a_signed_in_admin(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], path: str
) -> None:
    async with client_for(database_url, sessionmaker, signed_in=False) as client:
        response = await client.get(path)

    assert response.status_code == 401


async def test_admin_responses_are_never_cached(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, sessionmaker) as client:
        response = await client.get("/api/admin/conversations")

    assert response.headers["cache-control"] == "no-store"


# The list


async def test_list_summarises_each_conversation(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    conversation_id = await add_conversation(
        sessionmaker,
        FUTURE,
        [
            ("What projects are there?", "0.0010", Rating.UP),
            ("And which stack?", "0.0025", Rating.DOWN),
        ],
    )

    async with client_for(database_url, sessionmaker) as client:
        response = await client.get("/api/admin/conversations", params={"limit": 1})

    assert response.status_code == 200
    [summary] = response.json()["items"]
    assert summary["id"] == str(conversation_id)
    assert summary["question_count"] == 2
    assert summary["first_question"] == "What projects are there?"
    assert Decimal(summary["cost_usd"]) == Decimal("0.0035")
    assert summary["has_negative_feedback"] is True


async def test_list_shortens_a_long_first_question(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await add_conversation(sessionmaker, FUTURE, [("x" * 450, "0.001", None)])

    async with client_for(database_url, sessionmaker) as client:
        response = await client.get("/api/admin/conversations", params={"limit": 1})

    [summary] = response.json()["items"]
    assert len(summary["first_question"]) == 200
    assert summary["has_negative_feedback"] is False


async def test_pages_follow_each_other_without_gaps_or_repeats(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # Five conversations, two of them started at the very same moment (the id breaks the tie)
    times = [FUTURE + timedelta(minutes=m) for m in (5, 4, 4, 2, 1)]
    expected = [
        await add_conversation(sessionmaker, at, [(f"Q{i}", "0.001", None)])
        for i, at in enumerate(times)
    ]
    # Same created_at: the larger id (added later) comes first
    expected[1], expected[2] = expected[2], expected[1]

    seen: list[str] = []
    async with client_for(database_url, sessionmaker) as client:
        cursor: str | None = None
        for _ in range(3):
            params: dict[str, str | int] = {"limit": 2}
            if cursor is not None:
                params["cursor"] = cursor
            body = (await client.get("/api/admin/conversations", params=params)).json()
            seen.extend(item["id"] for item in body["items"])
            cursor = body["next_cursor"]

    assert seen[:5] == [str(c) for c in expected]


async def test_the_last_page_has_no_cursor(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await add_conversation(sessionmaker, FUTURE, [("Only one", "0.001", None)])

    async with client_for(database_url, sessionmaker) as client:
        # Other tests leave far fewer than 100 conversations: this page is the last one
        body = (await client.get("/api/admin/conversations", params={"limit": 100})).json()

    assert body["items"]
    assert body["next_cursor"] is None


@pytest.mark.parametrize("cursor", ["not-a-cursor", "!!!", "eyJ0IjoxfQ"])
async def test_a_bad_cursor_is_a_400(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], cursor: str
) -> None:
    async with client_for(database_url, sessionmaker) as client:
        response = await client.get("/api/admin/conversations", params={"cursor": cursor})

    assert response.status_code == 400


@pytest.mark.parametrize("limit", [0, 101, -1])
async def test_a_limit_outside_1_to_100_is_refused(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], limit: int
) -> None:
    async with client_for(database_url, sessionmaker) as client:
        response = await client.get("/api/admin/conversations", params={"limit": limit})

    assert response.status_code == 422


# One conversation


async def test_detail_shows_every_question_in_order_with_its_trace(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    conversation_id = await add_conversation(
        sessionmaker,
        FUTURE,
        [("First?", "0.001", None), ("Second?", "0.002", Rating.UP)],
    )

    async with client_for(database_url, sessionmaker) as client:
        response = await client.get(f"/api/admin/conversations/{conversation_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == str(conversation_id)
    first, second = body["questions"]
    assert (first["question"], second["question"]) == ("First?", "Second?")
    assert (first["rating"], second["rating"]) == (None, "up")
    assert second["answer"] == "Answer to: Second?"
    assert second["retrieved"] == [
        {
            "chunk_id": 7,
            "document_path": "cv.md",
            "heading_path": ["Jane Doe", "Experience"],
            "score": 0.81,
            "pinned": False,
        }
    ]
    assert second["sources"][0]["chunk_id"] == 7
    assert Decimal(second["cost_usd"]) == Decimal("0.002")
    assert (second["input_tokens"], second["duration_ms"]) == (1000, 1200)


async def test_detail_of_an_unknown_conversation_is_a_404(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, sessionmaker) as client:
        response = await client.get(f"/api/admin/conversations/{uuid.uuid4()}")

    assert response.status_code == 404
