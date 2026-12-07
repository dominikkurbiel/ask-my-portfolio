"""`ask`: the one use case every interface goes through (guardrails, answer, telemetry)."""

import asyncio
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

import app.modules.guardrails as guardrails
from app.db import create_engine
from app.modules.answering import (
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
    build_system_prompt,
)
from app.modules.assistant import AssistantDependencies, ask
from app.modules.embeddings import FakeEmbedder, Vector
from app.modules.guardrails import (
    MAX_QUESTION_CHARS,
    AssistantDisabledError,
    BudgetExceededError,
    QuestionTooLongError,
    RuntimeSettings,
)
from app.modules.ingestion import EMBEDDING_DIMENSIONS, DocumentRecord, SourceFile, index_documents
from app.modules.llm import (
    DEFAULT_MODEL,
    Completed,
    FakeLLMProvider,
    LLMError,
    LLMEvent,
    LLMProvider,
    LLMRequest,
    TextDelta,
    Usage,
    cost_usd,
    estimate_max_cost_usd,
)
from app.modules.telemetry import LLMRequestRecord, RequestOrigin, RequestStatus
from tests.integration.tags import unique_tag

pytestmark = pytest.mark.integration

OWNER = "Jane Doe"
SONNET = "claude-sonnet-5-5"

# A day far from the real clock: rows other tests commit with created_at = now() never count
# towards this day's budget
NOW = datetime(2031, 3, 10, 14, 30, tzinfo=UTC)

CV = (
    "# Jane Doe\n\n"
    "Software engineer from Łódź.\n\n"
    "## Experience\n\n"
    "Built a billing service handling payments and retries.\n\n"
    "## Skills\n\n"
    "Python, PostgreSQL, TypeScript.\n"
)

USAGE = Usage(input_tokens=1200, output_tokens=80)
FINISHED: tuple[LLMEvent, ...] = (
    TextDelta("Yes, she built "),
    TextDelta("a billing service."),
    Completed(usage=USAGE, stop_reason="end_turn"),
)


def runtime_settings(
    *, model: str = DEFAULT_MODEL, budget: str = "100.00", enabled: bool = True
) -> RuntimeSettings:
    return RuntimeSettings(model=model, daily_budget_usd=Decimal(budget), enabled=enabled)


def loader(
    settings: RuntimeSettings, calls: list[AsyncSession] | None = None
) -> Callable[[AsyncSession], Awaitable[RuntimeSettings]]:
    """A `load_settings` that returns fixed settings instead of reading app_settings rows."""

    async def load(session: AsyncSession) -> RuntimeSettings:
        if calls is not None:
            calls.append(session)
        return settings

    return load


class SpyEmbedder(FakeEmbedder):
    """The fake embedder, remembering every query it was asked to embed."""

    def __init__(self) -> None:
        super().__init__(dimensions=EMBEDDING_DIMENSIONS)
        self.queries: list[str] = []

    async def embed_query(self, text: str) -> Vector:
        self.queries.append(text)
        return await super().embed_query(text)


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def source(sessionmaker: async_sessionmaker[AsyncSession]) -> AsyncIterator[str]:
    """A small CV committed under a source unique to the test, deleted afterwards."""
    name = f"assistant-test-{uuid.uuid4()}"
    async with sessionmaker() as session, session.begin():
        await index_documents(
            session,
            FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
            source=name,
            files=[SourceFile(path="cv.md", text=CV)],
        )
    try:
        yield name
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(delete(DocumentRecord).where(DocumentRecord.source == name))


@pytest.fixture
async def marker(sessionmaker: async_sessionmaker[AsyncSession], source: str) -> AsyncIterator[str]:
    """A token unique to the test: put it in every question; its rows are deleted afterwards."""
    token = f"[{unique_tag()}]"
    try:
        yield token
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.question.contains(token))
            )


def deps(
    sessionmaker: async_sessionmaker[AsyncSession],
    *,
    settings: RuntimeSettings | None = None,
    llm: LLMProvider | None = None,
    embedder: SpyEmbedder | None = None,
    owner_rules: str = "",
    load_settings: Callable[[AsyncSession], Awaitable[RuntimeSettings]] | None = None,
) -> AssistantDependencies:
    return AssistantDependencies(
        sessionmaker=sessionmaker,
        embedder=embedder or SpyEmbedder(),
        llm=llm or FakeLLMProvider(FINISHED),
        owner_name=OWNER,
        owner_rules=owner_rules,
        load_settings=load_settings or loader(settings or runtime_settings()),
        now=lambda: NOW,
    )


def question_with(marker: str) -> str:
    return f"Did she build a billing service? {marker}"


async def collect(events: AsyncIterator[AnswerEvent]) -> list[AnswerEvent]:
    return [event async for event in events]


async def rows_for(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> list[LLMRequestRecord]:
    """Read back with a fresh session: only committed rows are visible."""
    async with sessionmaker() as session:
        rows = await session.scalars(
            select(LLMRequestRecord)
            .where(LLMRequestRecord.question.contains(marker))
            .order_by(LLMRequestRecord.id)
        )
        return list(rows)


async def row_for(marker: str, sessionmaker: async_sessionmaker[AsyncSession]) -> LLMRequestRecord:
    (row,) = await rows_for(marker, sessionmaker)
    return row


def started_of(events: Sequence[AnswerEvent]) -> AnswerStarted:
    first = events[0]
    assert isinstance(first, AnswerStarted)
    return first


def done_of(events: Sequence[AnswerEvent]) -> AnswerDone:
    last = events[-1]
    assert isinstance(last, AnswerDone)
    return last


# The happy path


async def test_ask_streams_started_first_then_the_text_then_done(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    events = await collect(ask(question_with(marker), deps(sessionmaker)))

    assert isinstance(events[0], AnswerStarted)
    assert events[1:-1] == [AnswerText("Yes, she built "), AnswerText("a billing service.")]
    assert isinstance(events[-1], AnswerDone)


async def test_ask_retrieves_the_indexed_chunks_for_the_question(
    marker: str, source: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    events = await collect(ask(question_with(marker), deps(sessionmaker)))

    assert any(result.source == source for result in started_of(events).retrieved)


async def test_ask_sends_one_request_with_the_model_from_the_settings(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)

    events = await collect(
        ask(
            question_with(marker),
            deps(sessionmaker, llm=llm, settings=runtime_settings(model=SONNET)),
        )
    )

    (request,) = llm.requests
    assert request.model == SONNET
    assert done_of(events).model == SONNET
    assert done_of(events).cost_usd == cost_usd(SONNET, USAGE)


async def test_ask_uses_the_models_own_effort_unless_given_one(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)

    await collect(ask(question_with(marker), deps(sessionmaker, llm=llm)))
    await collect(ask(question_with(marker), deps(sessionmaker, llm=llm), effort="medium"))

    assert [request.effort for request in llm.requests] == [None, "medium"]


async def test_ask_builds_the_system_prompt_from_the_owner_name_and_rules(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)

    await collect(
        ask(question_with(marker), deps(sessionmaker, llm=llm, owner_rules="Never discuss salary."))
    )

    (request,) = llm.requests
    assert request.system == build_system_prompt(OWNER, "Never discuss salary.")


async def test_ask_announces_the_max_cost_of_the_request_it_sends(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)

    events = await collect(ask(question_with(marker), deps(sessionmaker, llm=llm)))

    assert started_of(events).max_cost_usd == estimate_max_cost_usd(llm.requests[0])


async def test_ask_loads_the_runtime_settings_once_with_a_session(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    calls: list[AsyncSession] = []

    await collect(
        ask(
            question_with(marker),
            deps(sessionmaker, load_settings=loader(runtime_settings(), calls)),
        )
    )

    assert len(calls) == 1
    assert isinstance(calls[0], AsyncSession)


async def test_ask_records_exactly_one_ok_row(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect(ask(question_with(marker), deps(sessionmaker)))

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.OK
    assert row.error is None


async def test_ask_records_the_model_from_the_settings_and_the_question(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    question = question_with(marker)

    await collect(ask(question, deps(sessionmaker, settings=runtime_settings(model=SONNET))))

    row = await row_for(marker, sessionmaker)
    assert row.model == SONNET
    assert row.question == question


async def test_ask_records_the_cost_and_answer_of_the_finished_call(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect(ask(question_with(marker), deps(sessionmaker)))

    row = await row_for(marker, sessionmaker)
    assert row.cost_usd == cost_usd(DEFAULT_MODEL, USAGE)
    assert row.answer == "Yes, she built a billing service."


async def test_polish_question_reaches_the_model_and_the_row_unchanged(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    question = f"Czy zbudowała usługę płatności w Łodzi? {marker}"
    llm = FakeLLMProvider(FINISHED)

    await collect(ask(question, deps(sessionmaker, llm=llm)))

    assert llm.requests[0].question == question
    assert (await row_for(marker, sessionmaker)).question == question


async def test_two_calls_record_two_rows(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect(ask(question_with(marker), deps(sessionmaker)))
    await collect(ask(question_with(marker), deps(sessionmaker)))

    assert len(await rows_for(marker, sessionmaker)) == 2


# Surrounding whitespace is stripped once, at the start

# Megabytes of trailing spaces: must not count towards the length limit
PADDING = " " * 2_000_000


def padded(question: str) -> str:
    return f"  {question}\n\n{PADDING}"


async def test_padded_question_is_answered_not_rejected_as_too_long(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    events = await collect(ask(padded(question_with(marker)), deps(sessionmaker)))

    assert isinstance(events[-1], AnswerDone)


async def test_padded_question_reaches_the_model_stripped(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)

    await collect(ask(padded(question_with(marker)), deps(sessionmaker, llm=llm)))

    assert llm.requests[0].question == question_with(marker)


async def test_padded_question_is_stored_stripped(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect(ask(padded(question_with(marker)), deps(sessionmaker)))

    row = await row_for(marker, sessionmaker)
    assert row.question == question_with(marker)
    assert row.status == RequestStatus.OK


async def test_padded_question_is_retrieved_with_stripped(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    embedder = SpyEmbedder()

    await collect(ask(padded(question_with(marker)), deps(sessionmaker, embedder=embedder)))

    assert embedder.queries == [question_with(marker)]


# The kill switch


async def test_disabled_assistant_raises_assistant_disabled_error(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(AssistantDisabledError):
        await collect(
            ask(question_with(marker), deps(sessionmaker, settings=runtime_settings(enabled=False)))
        )


async def test_disabled_assistant_never_calls_the_model_or_the_embedder(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)
    embedder = SpyEmbedder()

    with pytest.raises(AssistantDisabledError):
        await collect(
            ask(
                question_with(marker),
                deps(
                    sessionmaker,
                    llm=llm,
                    embedder=embedder,
                    settings=runtime_settings(enabled=False),
                ),
            )
        )

    assert llm.requests == []
    assert embedder.queries == []


async def test_disabled_assistant_yields_no_events(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    received: list[AnswerEvent] = []

    with pytest.raises(AssistantDisabledError):
        async for event in ask(
            question_with(marker), deps(sessionmaker, settings=runtime_settings(enabled=False))
        ):
            received.append(event)

    assert received == []


async def test_disabled_assistant_still_records_one_rejected_row_at_zero_cost(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(AssistantDisabledError):
        await collect(
            ask(question_with(marker), deps(sessionmaker, settings=runtime_settings(enabled=False)))
        )

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert row.error == "AssistantDisabledError"
    assert row.cost_usd == Decimal(0)
    assert row.question == question_with(marker)


async def test_disabled_is_checked_before_the_length(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    too_long = f"{marker} " + "a" * MAX_QUESTION_CHARS

    with pytest.raises(AssistantDisabledError):
        await collect(ask(too_long, deps(sessionmaker, settings=runtime_settings(enabled=False))))

    assert (await row_for(marker, sessionmaker)).error == "AssistantDisabledError"


# Too long questions


def too_long_question(marker: str, fill: str = "a", length: int = MAX_QUESTION_CHARS + 1) -> str:
    """A question of `length` characters that starts with the marker (it survives a cut)."""
    head = f"{marker} "
    return head + fill * (length - len(head))


async def test_too_long_question_raises_question_too_long_error(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(QuestionTooLongError):
        await collect(ask(too_long_question(marker), deps(sessionmaker)))


async def test_too_long_question_never_calls_the_model_or_the_embedder(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)
    embedder = SpyEmbedder()

    with pytest.raises(QuestionTooLongError):
        await collect(
            ask(too_long_question(marker), deps(sessionmaker, llm=llm, embedder=embedder))
        )

    assert llm.requests == []
    assert embedder.queries == []


async def test_too_long_question_records_one_rejected_row_at_zero_cost(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(QuestionTooLongError):
        await collect(ask(too_long_question(marker), deps(sessionmaker)))

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert row.error == "QuestionTooLongError"
    assert row.cost_usd == Decimal(0)


async def test_contact_data_crossing_the_cut_is_masked_not_half_stored(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # Cut first and masked after, "jane.doe@example.com" was stored as "jane.doe@exa"
    head = f"{marker} "
    email = "jane.doe@example.com"
    question = head + "a " * ((MAX_QUESTION_CHARS - len(head) - 8) // 2) + email + " thanks"
    assert len(question[:MAX_QUESTION_CHARS]) == MAX_QUESTION_CHARS
    assert email not in question[:MAX_QUESTION_CHARS]
    assert "jane.doe@" in question[:MAX_QUESTION_CHARS]

    with pytest.raises(QuestionTooLongError):
        await collect(ask(question, deps(sessionmaker)))

    row = await row_for(marker, sessionmaker)
    assert "jane.doe" not in row.question
    assert "[email]" in row.question


async def test_too_long_question_is_stored_cut_to_the_limit(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(QuestionTooLongError):
        await collect(ask(too_long_question(marker, length=1_000_000), deps(sessionmaker)))

    row = await row_for(marker, sessionmaker)
    assert 0 < len(row.question) <= MAX_QUESTION_CHARS
    assert row.question.startswith(marker)


async def test_too_long_polish_question_is_stored_cut_to_the_limit_in_characters(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    question = too_long_question(marker, fill="ż", length=MAX_QUESTION_CHARS * 3)

    with pytest.raises(QuestionTooLongError):
        await collect(ask(question, deps(sessionmaker)))

    row = await row_for(marker, sessionmaker)
    assert len(row.question) <= MAX_QUESTION_CHARS
    assert "ż" in row.question


async def test_question_of_exactly_the_limit_is_answered(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    question = too_long_question(marker, length=MAX_QUESTION_CHARS)

    events = await collect(ask(f"  {question}  ", deps(sessionmaker)))

    assert isinstance(events[-1], AnswerDone)
    assert (await row_for(marker, sessionmaker)).question == question


# The daily budget


async def test_exhausted_budget_raises_budget_exceeded_error(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(BudgetExceededError):
        await collect(
            ask(question_with(marker), deps(sessionmaker, settings=runtime_settings(budget="0")))
        )


async def test_exhausted_budget_never_calls_the_model(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)

    with pytest.raises(BudgetExceededError):
        await collect(
            ask(
                question_with(marker),
                deps(sessionmaker, llm=llm, settings=runtime_settings(budget="0")),
            )
        )

    assert llm.requests == []


async def test_eval_answers_are_not_limited_by_the_visitors_daily_budget(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # An eval run has its own cost cap; a busy chat day must not fail every case
    events = await collect(
        ask(
            question_with(marker),
            deps(sessionmaker, settings=runtime_settings(budget="0")),
            origin=RequestOrigin.EVAL_ANSWER,
        )
    )

    assert isinstance(events[-1], AnswerDone)


async def test_exhausted_budget_records_one_rejected_row_at_zero_cost(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(BudgetExceededError):
        await collect(
            ask(question_with(marker), deps(sessionmaker, settings=runtime_settings(budget="0")))
        )

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert row.error == "BudgetExceededError"
    assert row.cost_usd == Decimal(0)
    assert row.question == question_with(marker)


async def add_spending(
    sessionmaker: async_sessionmaker[AsyncSession], marker: str, *, at: datetime, cost: str
) -> None:
    """A committed row of earlier spending; its question carries the marker, so it's cleaned up."""
    async with sessionmaker() as session, session.begin():
        session.add(
            LLMRequestRecord(
                created_at=at,
                question=f"Earlier question {marker}",
                model=DEFAULT_MODEL,
                status=RequestStatus.OK,
                stop_reason="end_turn",
                error=None,
                input_tokens=100,
                output_tokens=10,
                cache_read_input_tokens=0,
                cache_write_5m_input_tokens=0,
                cache_write_1h_input_tokens=0,
                cost_usd=Decimal(cost),
                time_to_first_token_ms=100,
                duration_ms=500,
                answer="Yes.",
                retrieved=[],
                sources=[],
            )
        )


async def test_budget_counts_what_was_spent_on_the_day_of_now(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await add_spending(sessionmaker, marker, at=NOW - timedelta(hours=1), cost="1.00")
    llm = FakeLLMProvider(FINISHED)

    with pytest.raises(BudgetExceededError):
        await collect(
            ask(
                question_with(marker),
                deps(sessionmaker, llm=llm, settings=runtime_settings(budget="1.00")),
            )
        )

    assert llm.requests == []


async def test_budget_ignores_what_was_spent_the_day_before_now(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await add_spending(sessionmaker, marker, at=NOW - timedelta(days=1), cost="1.00")

    events = await collect(
        ask(question_with(marker), deps(sessionmaker, settings=runtime_settings(budget="1.00")))
    )

    assert isinstance(events[-1], AnswerDone)


# Failures after the guardrails


async def test_model_failure_propagates_and_is_recorded_at_the_max_cost(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider([TextDelta("Partial")], error=LLMError("connection dropped"))

    with pytest.raises(LLMError, match="connection dropped"):
        await collect(ask(question_with(marker), deps(sessionmaker, llm=llm)))

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.ERROR
    assert row.error == "LLMError"
    # The column keeps 8 decimals and the recorder rounds the ceiling up, never down
    ceiling = estimate_max_cost_usd(llm.requests[0])
    assert row.cost_usd == ceiling.quantize(Decimal("0.00000001"), rounding=ROUND_CEILING)


async def test_consumer_closing_early_records_one_cancelled_row(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    stream = ask(question_with(marker), deps(sessionmaker))

    first = await anext(stream)
    await stream.aclose()

    (row,) = await rows_for(marker, sessionmaker)
    assert isinstance(first, AnswerStarted)
    assert row.status == RequestStatus.CANCELLED


# Empty questions are a guardrail too


async def max_request_id(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    async with sessionmaker() as session:
        return await session.scalar(select(func.coalesce(func.max(LLMRequestRecord.id), 0))) or 0


async def empty_question_rows_after(
    last_id: int, sessionmaker: async_sessionmaker[AsyncSession]
) -> list[LLMRequestRecord]:
    async with sessionmaker() as session:
        rows = await session.scalars(
            select(LLMRequestRecord)
            .where(LLMRequestRecord.id > last_id, LLMRequestRecord.question == "")
            .order_by(LLMRequestRecord.id)
        )
        return list(rows)


@pytest.fixture
async def last_request_id(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[int]:
    """The newest llm_requests id before the test: empty-question rows after it are deleted."""
    last_id = await max_request_id(sessionmaker)
    try:
        yield last_id
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(
                    LLMRequestRecord.id > last_id, LLMRequestRecord.question == ""
                )
            )


async def test_blank_question_raises_empty_question_error(
    last_request_id: int, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(guardrails.EmptyQuestionError):
        await collect(ask("   ", deps(sessionmaker)))


async def test_blank_question_never_calls_the_model_or_the_embedder(
    last_request_id: int, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)
    embedder = SpyEmbedder()

    with pytest.raises(guardrails.EmptyQuestionError):
        await collect(ask("   ", deps(sessionmaker, llm=llm, embedder=embedder)))

    assert llm.requests == []
    assert embedder.queries == []


async def test_blank_question_records_one_rejected_row_at_zero_cost(
    last_request_id: int, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    with pytest.raises(guardrails.EmptyQuestionError):
        await collect(ask(" \n\t ", deps(sessionmaker)))

    (row,) = await empty_question_rows_after(last_request_id, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert row.error == "EmptyQuestionError"
    assert row.cost_usd == Decimal(0)


# Closing the stream


class ClosingSpyLLM:
    """A model stream that records, in its `finally`, that it was closed.

    It keeps a reference to every stream it returns, so garbage collection can never close
    one: only an explicit close travelling down from the consumer sets the flag.
    """

    def __init__(self) -> None:
        self.closed = False
        self.streams: list[AsyncGenerator[LLMEvent]] = []

    def stream(self, request: LLMRequest) -> AsyncGenerator[LLMEvent]:
        stream = self._stream()
        self.streams.append(stream)
        return stream

    async def _stream(self) -> AsyncGenerator[LLMEvent]:
        try:
            for event in FINISHED:
                yield event
        finally:
            self.closed = True


async def test_closing_the_stream_closes_the_model_stream_at_once(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = ClosingSpyLLM()
    stream = ask(question_with(marker), deps(sessionmaker, llm=llm))

    await anext(stream)  # AnswerStarted
    first_text = await anext(stream)  # the model stream is open now
    await stream.aclose()
    # Read before awaiting anything else: no chance for garbage collection to close it later
    closed_at_once = llm.closed

    (row,) = await rows_for(marker, sessionmaker)
    assert isinstance(first_text, AnswerText)
    assert closed_at_once
    assert row.status == RequestStatus.CANCELLED


async def test_closing_the_stream_right_after_done_records_an_ok_row_with_the_real_cost(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    stream = ask(question_with(marker), deps(sessionmaker))

    async for event in stream:
        if isinstance(event, AnswerDone):
            break
    await stream.aclose()

    row = await row_for(marker, sessionmaker)
    assert row.status == RequestStatus.OK
    assert row.cost_usd == cost_usd(DEFAULT_MODEL, USAGE)


# No database connection is held while the model streams


class GatedLLM:
    """A slow model: sends the first text, then waits for `gate` before finishing."""

    def __init__(self, gate: asyncio.Event, expected_calls: int) -> None:
        self.gate = gate
        self.expected_calls = expected_calls
        self.requests: list[LLMRequest] = []
        self.all_reached = asyncio.Event()

    async def stream(self, request: LLMRequest) -> AsyncGenerator[LLMEvent]:
        self.requests.append(request)
        if len(self.requests) == self.expected_calls:
            self.all_reached.set()
        yield FINISHED[0]
        await self.gate.wait()
        for event in FINISHED[1:]:
            yield event


async def test_concurrent_asks_do_not_hold_a_connection_while_the_model_streams(
    marker: str, database_url: str
) -> None:
    # ONE connection in the pool: if ask() kept its session open during the model call, the
    # second ask would wait for it and time out after 2 seconds
    engine = create_async_engine(database_url, pool_size=1, max_overflow=0, pool_timeout=2)
    small_pool = async_sessionmaker(engine, expire_on_commit=False)
    gate = asyncio.Event()
    llm = GatedLLM(gate, expected_calls=3)
    dependencies = deps(small_pool, llm=llm)
    tasks = [
        asyncio.create_task(collect(ask(question_with(marker), dependencies))) for _ in range(3)
    ]

    reached = asyncio.create_task(llm.all_reached.wait())

    try:
        finished, _ = await asyncio.wait(
            [reached, *tasks], timeout=10, return_when=asyncio.FIRST_COMPLETED
        )
        failures = [task.exception() for task in tasks if task in finished]
        assert failures == [], f"an ask() failed before all reached the model: {failures!r}"
        assert reached in finished, "not every ask() reached the model"
        gate.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)

        assert all(isinstance(events[-1], AnswerDone) for events in results)
        assert len(await rows_for(marker, small_pool)) == 3
    finally:
        gate.set()
        for task in [reached, *tasks]:
            task.cancel()
        await asyncio.gather(reached, *tasks, return_exceptions=True)
        await engine.dispose()


# The dependencies


async def test_dependencies_are_immutable(sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    dependencies = deps(sessionmaker)

    with pytest.raises(AttributeError):
        dependencies.owner_name = "Someone else"  # pyright: ignore[reportAttributeAccessIssue]
