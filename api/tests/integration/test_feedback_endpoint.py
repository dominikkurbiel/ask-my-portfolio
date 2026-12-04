"""POST /api/feedback: rating an answer 👍/👎, on a real database."""

import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import create_engine
from app.main import create_app
from app.modules.embeddings import FakeEmbedder
from app.modules.feedback import AnswerFeedbackRecord, Rating
from app.modules.ingestion import EMBEDDING_DIMENSIONS
from app.modules.llm import DEFAULT_MODEL
from app.modules.telemetry import LLMRequestRecord, RequestStatus

pytestmark = pytest.mark.integration


@asynccontextmanager
async def client_for(database_url: str) -> AsyncGenerator[AsyncClient]:
    # No API key and no owner: feedback doesn't need the assistant
    app = create_app(
        Settings(environment="test", database_url=database_url, anthropic_api_key=None),
        embedder=FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def answers(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[list[uuid.UUID]]:
    """Public ids of the llm_requests rows a test adds (via `add_answer`); deleted afterwards,
    and their feedback with them (ON DELETE CASCADE)."""
    created: list[uuid.UUID] = []
    try:
        yield created
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.public_id.in_(created))
            )


async def add_answer(
    sessionmaker: async_sessionmaker[AsyncSession],
    answers: list[uuid.UUID],
    status: RequestStatus = RequestStatus.OK,
) -> uuid.UUID:
    public_id = uuid.uuid4()
    async with sessionmaker() as session, session.begin():
        session.add(
            LLMRequestRecord(
                public_id=public_id,
                question="Did she build a billing service?",
                model=DEFAULT_MODEL,
                status=status,
                stop_reason="end_turn",
                error=None,
                input_tokens=100,
                output_tokens=10,
                cache_read_input_tokens=0,
                cache_write_5m_input_tokens=0,
                cache_write_1h_input_tokens=0,
                cost_usd=Decimal("0.001"),
                time_to_first_token_ms=100,
                duration_ms=500,
                answer="Yes.",
                retrieved=[],
                sources=[],
            )
        )
    answers.append(public_id)
    return public_id


async def ratings_of(
    sessionmaker: async_sessionmaker[AsyncSession], request_id: uuid.UUID
) -> list[str]:
    async with sessionmaker() as session:
        rows = await session.scalars(
            select(AnswerFeedbackRecord.rating).where(AnswerFeedbackRecord.request_id == request_id)
        )
        return list(rows)


def body(request_id: uuid.UUID, rating: str) -> dict[str, str]:
    return {"request_id": str(request_id), "rating": rating}


@pytest.mark.parametrize("rating", [Rating.UP, Rating.DOWN])
async def test_rating_an_answer_stores_it(
    database_url: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    answers: list[uuid.UUID],
    rating: Rating,
) -> None:
    request_id = await add_answer(sessionmaker, answers)

    async with client_for(database_url) as client:
        response = await client.post("/api/feedback", json=body(request_id, rating))

    assert response.status_code == 204
    assert await ratings_of(sessionmaker, request_id) == [rating.value]


async def test_rating_again_replaces_the_rating(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], answers: list[uuid.UUID]
) -> None:
    request_id = await add_answer(sessionmaker, answers)

    async with client_for(database_url) as client:
        await client.post("/api/feedback", json=body(request_id, "up"))
        response = await client.post("/api/feedback", json=body(request_id, "down"))

    assert response.status_code == 204
    assert await ratings_of(sessionmaker, request_id) == ["down"]


async def test_the_same_rating_twice_keeps_one_row(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], answers: list[uuid.UUID]
) -> None:
    request_id = await add_answer(sessionmaker, answers)

    async with client_for(database_url) as client:
        await client.post("/api/feedback", json=body(request_id, "up"))
        response = await client.post("/api/feedback", json=body(request_id, "up"))

    assert response.status_code == 204
    assert await ratings_of(sessionmaker, request_id) == ["up"]


async def test_ratings_of_different_answers_are_kept_apart(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], answers: list[uuid.UUID]
) -> None:
    first = await add_answer(sessionmaker, answers)
    second = await add_answer(sessionmaker, answers)

    async with client_for(database_url) as client:
        await client.post("/api/feedback", json=body(first, "up"))
        await client.post("/api/feedback", json=body(second, "down"))

    assert await ratings_of(sessionmaker, first) == ["up"]
    assert await ratings_of(sessionmaker, second) == ["down"]


@pytest.mark.parametrize("status", [RequestStatus.TRUNCATED, RequestStatus.REFUSED])
async def test_cut_short_and_refused_answers_can_be_rated(
    database_url: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    answers: list[uuid.UUID],
    status: RequestStatus,
) -> None:
    request_id = await add_answer(sessionmaker, answers, status)

    async with client_for(database_url) as client:
        response = await client.post("/api/feedback", json=body(request_id, "down"))

    assert response.status_code == 204


@pytest.mark.parametrize(
    "status", [RequestStatus.ERROR, RequestStatus.CANCELLED, RequestStatus.REJECTED]
)
async def test_requests_without_a_model_answer_cannot_be_rated(
    database_url: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    answers: list[uuid.UUID],
    status: RequestStatus,
) -> None:
    request_id = await add_answer(sessionmaker, answers, status)

    async with client_for(database_url) as client:
        response = await client.post("/api/feedback", json=body(request_id, "up"))

    assert response.status_code == 404
    assert await ratings_of(sessionmaker, request_id) == []


async def test_an_unknown_answer_gets_404_with_the_same_message(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], answers: list[uuid.UUID]
) -> None:
    # "Unknown" and "not rateable" look the same: probing ids tells nothing
    failed = await add_answer(sessionmaker, answers, RequestStatus.ERROR)

    async with client_for(database_url) as client:
        unknown = await client.post("/api/feedback", json=body(uuid.uuid4(), "up"))
        not_rateable = await client.post("/api/feedback", json=body(failed, "up"))

    assert unknown.status_code == 404
    assert unknown.json() == not_rateable.json()


@pytest.mark.parametrize(
    "payload",
    [
        {"request_id": "1", "rating": "up"},
        {"request_id": "not-a-uuid", "rating": "up"},
        {"request_id": str(uuid.uuid4()), "rating": "meh"},
        {"request_id": str(uuid.uuid4())},
        {"rating": "up"},
    ],
)
async def test_invalid_bodies_are_rejected_with_422(
    database_url: str, payload: dict[str, str]
) -> None:
    async with client_for(database_url) as client:
        response = await client.post("/api/feedback", json=payload)

    assert response.status_code == 422


async def test_deleting_an_answer_deletes_its_rating(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession], answers: list[uuid.UUID]
) -> None:
    # Old logs will be cleaned up (stage 5): their ratings must not block or outlive them
    request_id = await add_answer(sessionmaker, answers)
    async with client_for(database_url) as client:
        await client.post("/api/feedback", json=body(request_id, "up"))

    async with sessionmaker() as session, session.begin():
        await session.execute(
            delete(LLMRequestRecord).where(LLMRequestRecord.public_id == request_id)
        )

    assert await ratings_of(sessionmaker, request_id) == []


@pytest.mark.parametrize("headers", [{}, {"content-type": "text/plain"}])
async def test_a_body_not_sent_as_json_is_rejected(
    database_url: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    answers: list[uuid.UUID],
    headers: dict[str, str],
) -> None:
    request_id = await add_answer(sessionmaker, answers)

    async with client_for(database_url) as client:
        response = await client.post(
            "/api/feedback", content=json.dumps(body(request_id, "up")).encode(), headers=headers
        )

    assert response.status_code == 415
    assert await ratings_of(sessionmaker, request_id) == []
