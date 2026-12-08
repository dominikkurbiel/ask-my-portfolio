"""GET /api/admin/dashboard and the queries behind it, on a real database."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import create_engine
from app.main import create_app
from app.modules.admin import BudgetLevel
from app.modules.admin.dashboard import Dashboard, load_dashboard
from app.modules.auth import AdminSessionRecord, GitHubUser, start_session
from app.modules.conversations import ConversationRecord
from app.modules.embeddings import FakeEmbedder
from app.modules.feedback import AnswerFeedbackRecord, Rating
from app.modules.ingestion import EMBEDDING_DIMENSIONS
from app.modules.llm import DEFAULT_MODEL
from app.modules.telemetry import LLMRequestRecord, RequestOrigin, RequestStatus

pytestmark = pytest.mark.integration

ADMIN = GitHubUser(id=1234, login="jane-doe")
# "Now" for the queries: far in the future, so rows other tests leave never fall in its windows
NOW = datetime(2101, 3, 15, 12, 0, tzinfo=UTC)
TODAY = NOW.date()
# Everything this file adds is at or after this moment, so the cleanup finds it
OLDEST = NOW - timedelta(days=120)


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    yield maker
    async with maker() as session, session.begin():
        # Feedback goes with its answer (ON DELETE CASCADE)
        await session.execute(delete(LLMRequestRecord).where(LLMRequestRecord.created_at >= OLDEST))
        await session.execute(
            delete(ConversationRecord).where(ConversationRecord.created_at >= OLDEST)
        )
        await session.execute(delete(AdminSessionRecord))
    await engine.dispose()


async def add_conversation(
    sessionmaker: async_sessionmaker[AsyncSession], created_at: datetime
) -> tuple[int, uuid.UUID]:
    async with sessionmaker() as session, session.begin():
        conversation = ConversationRecord(created_at=created_at, last_message_at=created_at)
        session.add(conversation)
        await session.flush()
        await session.refresh(conversation, ["public_id"])
        return conversation.id, conversation.public_id


async def add_request(
    sessionmaker: async_sessionmaker[AsyncSession],
    created_at: datetime,
    *,
    cost: str = "0.001",
    origin: RequestOrigin = RequestOrigin.CHAT,
    status: RequestStatus = RequestStatus.OK,
    duration_ms: int = 1000,
    conversation_id: int | None = None,
    question: str = "What did Jane build?",
    rating: Rating | None = None,
    rated_at: datetime | None = None,
) -> uuid.UUID:
    """One logged model call; with `rating`, also a visitor's rating of it. Returns its id."""
    public_id = uuid.uuid4()
    async with sessionmaker() as session, session.begin():
        session.add(
            LLMRequestRecord(
                public_id=public_id,
                created_at=created_at,
                origin=origin.value,
                conversation_id=conversation_id,
                question=question,
                model=DEFAULT_MODEL,
                status=status.value,
                stop_reason="end_turn",
                error=None,
                input_tokens=1000,
                output_tokens=50,
                cache_read_input_tokens=0,
                cache_write_5m_input_tokens=0,
                cache_write_1h_input_tokens=0,
                cost_usd=Decimal(cost),
                time_to_first_token_ms=300,
                duration_ms=duration_ms,
                answer="An answer.",
                retrieved=[],
                sources=[],
            )
        )
        if rating is not None:
            await session.flush()
            moment = rated_at or created_at
            session.add(
                AnswerFeedbackRecord(
                    request_id=public_id, rating=rating.value, created_at=moment, updated_at=moment
                )
            )
    return public_id


async def dashboard_at(
    sessionmaker: async_sessionmaker[AsyncSession], *, days: int = 7, now: datetime = NOW
) -> Dashboard:
    async with sessionmaker() as session:
        return await load_dashboard(session, now=now, days=days)


def at(day: date, hour: int = 12) -> datetime:
    return datetime(day.year, day.month, day.day, hour, tzinfo=UTC)


# Daily costs


async def test_daily_costs_are_summed_per_utc_day_and_origin_with_empty_days_filled(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    yesterday = TODAY - timedelta(days=1)
    await add_request(sessionmaker, at(TODAY, 1), cost="0.10")
    await add_request(sessionmaker, at(TODAY, 2), cost="0.20")
    await add_request(sessionmaker, at(TODAY, 3), cost="0.50", origin=RequestOrigin.EVAL_ANSWER)
    await add_request(sessionmaker, at(yesterday), cost="1.25", origin=RequestOrigin.EVAL_JUDGE)

    dashboard = await dashboard_at(sessionmaker, days=7)

    assert [entry.day for entry in dashboard.daily_costs] == [
        TODAY - timedelta(days=offset) for offset in range(6, -1, -1)
    ]
    today_entry = dashboard.daily_costs[-1]
    assert today_entry.chat_usd == Decimal("0.30")
    assert today_entry.eval_answer_usd == Decimal("0.50")
    assert today_entry.eval_judge_usd == 0
    assert dashboard.daily_costs[-2].eval_judge_usd == Decimal("1.25")
    assert all(
        entry.chat_usd == entry.eval_answer_usd == entry.eval_judge_usd == 0
        for entry in dashboard.daily_costs[:-2]
    )


async def test_costs_outside_the_window_are_left_out(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await add_request(sessionmaker, at(TODAY - timedelta(days=7), 23), cost="9")  # before
    await add_request(sessionmaker, at(TODAY + timedelta(days=1), 0), cost="9")  # after today

    dashboard = await dashboard_at(sessionmaker, days=7)

    assert dashboard.since == at(TODAY - timedelta(days=6), 0)
    assert sum(entry.chat_usd for entry in dashboard.daily_costs) == 0


# Budget


async def test_budget_counts_only_todays_chat_spending(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    await add_request(sessionmaker, at(TODAY, 1), cost="0.85")
    await add_request(sessionmaker, at(TODAY, 2), cost="5", origin=RequestOrigin.EVAL_JUDGE)
    await add_request(sessionmaker, at(TODAY - timedelta(days=1)), cost="5")

    budget = (await dashboard_at(sessionmaker)).budget

    # The default budget: no app_settings rows in the test database
    assert budget.daily_budget_usd == Decimal("1.00")
    assert budget.spent_today_usd == Decimal("0.85")
    assert budget.share == Decimal("0.85")
    assert budget.level is BudgetLevel.WARNING
    assert budget.enabled is True
    assert budget.model == DEFAULT_MODEL


# Traffic


async def test_traffic_counts_visitors_conversations_questions_and_thumbs_down_in_the_window(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    conversation_id, _ = await add_conversation(sessionmaker, at(TODAY, 1))
    await add_conversation(sessionmaker, at(TODAY - timedelta(days=30)))  # outside 7 days
    await add_request(sessionmaker, at(TODAY, 1), conversation_id=conversation_id, duration_ms=1000)
    await add_request(
        sessionmaker,
        at(TODAY, 2),
        conversation_id=conversation_id,
        duration_ms=3000,
        rating=Rating.DOWN,
    )
    await add_request(sessionmaker, at(TODAY, 3), duration_ms=2000, rating=Rating.UP)
    # A question a guardrail stopped: counted as a question, not in the answer time
    await add_request(
        sessionmaker, at(TODAY, 4), status=RequestStatus.REJECTED, duration_ms=5, cost="0"
    )
    # Eval calls are not visitors' traffic
    await add_request(
        sessionmaker, at(TODAY, 5), origin=RequestOrigin.EVAL_ANSWER, rating=Rating.DOWN
    )

    traffic = (await dashboard_at(sessionmaker, days=7)).traffic

    assert traffic.conversations == 1
    assert traffic.questions == 4
    assert traffic.negative_feedback == 1
    assert traffic.median_duration_ms == 2000


async def test_traffic_of_an_empty_window_is_zero_with_no_median(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    traffic = (await dashboard_at(sessionmaker, days=1)).traffic

    assert (traffic.conversations, traffic.questions, traffic.negative_feedback) == (0, 0, 0)
    assert traffic.median_duration_ms is None


# Items to review


async def test_recent_thumbs_down_are_newest_rated_first_and_link_their_conversation(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    conversation_id, conversation_public_id = await add_conversation(sessionmaker, at(TODAY, 1))
    answers = [
        await add_request(
            sessionmaker,
            at(TODAY, 1) + timedelta(minutes=minute),
            conversation_id=conversation_id,
            question=f"Question {minute}",
            rating=Rating.DOWN,
            rated_at=at(TODAY, 2) + timedelta(minutes=minute),
        )
        for minute in range(7)
    ]
    await add_request(sessionmaker, at(TODAY, 3), rating=Rating.UP)

    recent = (await dashboard_at(sessionmaker)).recent_negative_feedback

    assert [item.answer_id for item in recent] == answers[::-1][:5]
    assert recent[0].question == "Question 6"
    assert recent[0].conversation_id == conversation_public_id
    assert recent[0].rated_at == at(TODAY, 2) + timedelta(minutes=6)


async def test_recent_conversations_are_the_newest_five(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    created = [(await add_conversation(sessionmaker, at(TODAY, hour)))[1] for hour in range(1, 8)]

    recent = (await dashboard_at(sessionmaker)).recent_conversations

    assert [conversation.id for conversation in recent] == created[::-1][:5]


# The endpoint


@pytest.fixture
async def client(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> AsyncIterator[AsyncClient]:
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
        yield client


async def sign_in(client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    async with sessionmaker() as session, session.begin():
        token = await start_session(session, ADMIN, datetime.now(UTC))
    client.cookies.set("admin_session", token)


async def test_dashboard_needs_a_signed_in_admin(client: AsyncClient) -> None:
    response = await client.get("/api/admin/dashboard")

    assert response.status_code == 401


async def test_dashboard_covers_thirty_days_by_default_and_is_not_cached(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.get("/api/admin/dashboard")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["days"] == 30
    assert len(body["daily_costs"]) == 30
    assert body["daily_costs"][-1]["day"] == datetime.now(UTC).date().isoformat()
    # Money as strings: exact, never a float
    assert isinstance(body["budget"]["spent_today_usd"], str)


@pytest.mark.parametrize("days", [0, 91])
async def test_dashboard_rejects_a_window_out_of_range(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], days: int
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.get("/api/admin/dashboard", params={"days": days})

    assert response.status_code == 422
