"""Telemetry: every answer stream is recorded as one committed `llm_requests` row."""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from types import TracebackType
from typing import Self, cast

import anyio
import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import create_engine
from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
    Source,
)
from app.modules.llm import DEFAULT_MODEL, LLMError, Usage, cost_usd
from app.modules.retrieval import SearchResult
from app.modules.telemetry import (
    LLMRequestRecord,
    RequestOrigin,
    RequestStatus,
    record_llm_call,
    record_llm_request,
)
from tests.integration.tags import unique_tag

pytestmark = pytest.mark.integration

MODEL = DEFAULT_MODEL

USAGE = Usage(
    input_tokens=1234,
    output_tokens=567,
    cache_read_input_tokens=890,
    cache_write_5m_input_tokens=12,
    cache_write_1h_input_tokens=34,
)

SKILLS = SearchResult(
    chunk_id=11,
    source="content",
    document_path="cv.md",
    heading_path=("Jane Doe", "Skills"),
    content="Python, PostgreSQL, TypeScript.",
    score=0.75,
)
EXPERIENCE = SearchResult(
    chunk_id=12,
    source="content",
    document_path="cv.md",
    heading_path=("Jane Doe", "Doświadczenie"),
    content="Zbudowała usługę płatności w Łodzi.",
    score=0.5,
)
RETRIEVED = (SKILLS, EXPERIENCE)

# The ceiling AnswerStarted announces before the model is called: 8 decimals fit Numeric(12, 8)
MAX_COST = Decimal("0.00051234")


def started(
    retrieved: tuple[SearchResult, ...] = RETRIEVED, max_cost_usd: Decimal = MAX_COST
) -> AnswerStarted:
    return AnswerStarted(retrieved=retrieved, max_cost_usd=max_cost_usd)


def source_of(result: SearchResult) -> Source:
    return Source(result.chunk_id, result.document_path, result.heading_path)


def done(
    *,
    usage: Usage = USAGE,
    stop_reason: str = "end_turn",
    sources: tuple[Source, ...] = (),
) -> AnswerDone:
    return AnswerDone(
        model=MODEL,
        usage=usage,
        cost_usd=cost_usd(MODEL, usage),
        stop_reason=stop_reason,
        sources=sources,
    )


class FakeClock:
    """A clock the test moves by hand, so timings are exact."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@dataclass(frozen=True)
class At:
    """In a scripted stream: move the clock to `time` before yielding the next event."""

    time: float


@dataclass(frozen=True)
class Raise:
    """In a scripted stream: raise `error` here."""

    error: Exception


type Step = AnswerEvent | At | Raise


async def scripted(steps: Sequence[Step], clock: FakeClock) -> AsyncIterator[AnswerEvent]:
    """A hand-made answer stream: events, clock moves and errors in the given order."""
    for step in steps:
        match step:
            case At():
                clock.now = step.time
            case Raise():
                raise step.error
            case _:
                yield step


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def question(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[str]:
    """A question unique to the test; the rows recorded for it are deleted afterwards."""
    marker = f"Czy zbudowała usługę płatności? [{unique_tag()}]"
    try:
        yield marker
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.question == marker)
            )


async def record(
    steps: Sequence[Step],
    *,
    question: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    clock: FakeClock | None = None,
    model: str = MODEL,
    origin: RequestOrigin = RequestOrigin.CHAT,
) -> list[AnswerEvent]:
    clock = clock or FakeClock()
    return [
        event
        async for event in record_llm_request(
            scripted(steps, clock),
            question=question,
            model=model,
            sessionmaker=sessionmaker,
            clock=clock,
            origin=origin,
        )
    ]


async def rows_for(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> list[LLMRequestRecord]:
    """Read back with a fresh session: only committed rows are visible."""
    async with sessionmaker() as session:
        rows = await session.scalars(
            select(LLMRequestRecord)
            .where(LLMRequestRecord.question == question)
            .order_by(LLMRequestRecord.id)
        )
        return list(rows)


async def row_for(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> LLMRequestRecord:
    (row,) = await rows_for(question, sessionmaker)
    return row


FINISHED: list[Step] = [
    started(),
    AnswerText("She built "),
    AnswerCitation(source_of(EXPERIENCE), "usługę płatności"),
    AnswerText("a billing service."),
    done(sources=(source_of(EXPERIENCE),)),
]


# Passing events through


async def test_every_event_passes_through_unchanged_and_in_order(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    events = await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert events == FINISHED


async def test_events_pass_through_as_the_same_objects(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    events = await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert all(got is sent for got, sent in zip(events, FINISHED, strict=True))


async def test_an_empty_stream_passes_through_as_empty(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    events = await record([], question=question, sessionmaker=sessionmaker)

    assert events == []


# The row of a finished answer


async def test_finished_answer_commits_exactly_one_row(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert len(await rows_for(question, sessionmaker)) == 1


async def test_row_stores_question_and_model(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker, model=MODEL)

    row = await row_for(question, sessionmaker)
    assert row.question == question
    assert row.model == MODEL


async def test_row_stores_the_token_counts_from_done(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.input_tokens == 1234
    assert row.output_tokens == 567
    assert row.cache_read_input_tokens == 890
    assert row.cache_write_5m_input_tokens == 12
    assert row.cache_write_1h_input_tokens == 34


async def test_row_stores_the_exact_cost_from_done_as_a_decimal(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert isinstance(row.cost_usd, Decimal)
    assert row.cost_usd == cost_usd(MODEL, USAGE)


async def test_row_stores_the_cost_from_done_even_if_it_differs_from_the_price_list(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    custom = AnswerDone(
        model=MODEL, usage=USAGE, cost_usd=Decimal("0.0123456"), stop_reason="end_turn", sources=()
    )

    await record([custom], question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).cost_usd == Decimal("0.0123456")


async def test_row_stores_the_stop_reason(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).stop_reason == "end_turn"


async def test_row_stores_the_answer_as_all_text_joined(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).answer == "She built a billing service."


async def test_answer_keeps_polish_characters(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [AnswerText("Tak, zbudowała "), AnswerText("usługę płatności."), done()]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).answer == "Tak, zbudowała usługę płatności."


async def test_answer_is_empty_when_no_text_was_streamed(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record([done()], question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).answer == ""


async def test_row_stores_the_sources_from_done(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [done(sources=(source_of(EXPERIENCE), source_of(SKILLS)))]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).sources == [
        {"chunk_id": 12, "document_path": "cv.md", "heading_path": ["Jane Doe", "Doświadczenie"]},
        {"chunk_id": 11, "document_path": "cv.md", "heading_path": ["Jane Doe", "Skills"]},
    ]


async def test_sources_are_empty_when_nothing_was_cited(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record([done(sources=())], question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).sources == []


async def test_row_stores_the_retrieved_chunks_with_scores_in_order(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).retrieved == [
        {
            "chunk_id": 11,
            "document_path": "cv.md",
            "heading_path": ["Jane Doe", "Skills"],
            "score": 0.75,
            "pinned": False,
        },
        {
            "chunk_id": 12,
            "document_path": "cv.md",
            "heading_path": ["Jane Doe", "Doświadczenie"],
            "score": 0.5,
            "pinned": False,
        },
    ]


async def test_row_marks_pinned_retrieved_chunks(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    profile = SearchResult(
        chunk_id=10,
        source="content",
        document_path="cv.md",
        heading_path=("Jane Doe", "Profil"),
        content="Inżynierka z ośmioletnim doświadczeniem.",
        score=0.05,
        pinned=True,
    )
    steps: list[Step] = [started(retrieved=(profile, SKILLS)), AnswerText("Tak."), done()]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert [
        (item["chunk_id"], item["pinned"])
        for item in (await row_for(question, sessionmaker)).retrieved
    ] == [(10, True), (11, False)]


async def test_retrieved_is_empty_when_nothing_was_retrieved(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [started(retrieved=()), AnswerText("I don't know."), done()]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).retrieved == []


async def test_finished_row_has_no_error(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).error is None


async def test_row_gets_a_creation_time_from_the_database(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert isinstance((await row_for(question, sessionmaker)).created_at, datetime)


# Status


@pytest.mark.parametrize(
    ("stop_reason", "status"),
    [
        ("end_turn", RequestStatus.OK),
        ("refusal", RequestStatus.REFUSED),
        ("max_tokens", RequestStatus.TRUNCATED),
    ],
)
async def test_status_follows_the_stop_reason(
    question: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    stop_reason: str,
    status: RequestStatus,
) -> None:
    steps: list[Step] = [AnswerText("..."), done(stop_reason=stop_reason)]

    await record(steps, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.status == status
    assert row.stop_reason == stop_reason


def test_request_status_values_are_the_stored_strings() -> None:
    assert {status.value for status in RequestStatus} == {
        "ok",
        "refused",
        "truncated",
        "error",
        "cancelled",
        "rejected",
    }


# Timings


async def test_duration_is_measured_from_the_start_of_iteration_to_the_end(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock(100.0)
    steps: list[Step] = [
        At(100.25),
        started(),
        At(100.5),
        AnswerText("Yes."),
        At(101.75),
        done(),
    ]

    await record(steps, question=question, sessionmaker=sessionmaker, clock=clock)

    assert (await row_for(question, sessionmaker)).duration_ms == 1750


async def test_time_to_first_token_is_measured_to_the_first_text(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock(100.0)
    steps: list[Step] = [
        At(100.25),
        started(),
        At(100.375),
        AnswerCitation(source_of(SKILLS), "Python"),
        At(100.5),
        AnswerText("Yes, "),
        At(101.0),
        AnswerText("she did."),
        At(101.75),
        done(),
    ]

    await record(steps, question=question, sessionmaker=sessionmaker, clock=clock)

    assert (await row_for(question, sessionmaker)).time_to_first_token_ms == 500


async def test_time_to_first_token_is_none_without_any_text(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock(100.0)
    steps: list[Step] = [started(retrieved=()), At(100.5), done()]

    await record(steps, question=question, sessionmaker=sessionmaker, clock=clock)

    row = await row_for(question, sessionmaker)
    assert row.time_to_first_token_ms is None
    assert row.duration_ms == 500


async def test_duration_is_zero_when_no_time_passes(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker, clock=FakeClock(5.0))

    row = await row_for(question, sessionmaker)
    assert row.duration_ms == 0
    assert row.time_to_first_token_ms == 0


# Errors in the wrapped stream


ERROR_STEPS: list[Step] = [
    started(),
    AnswerText("She built "),
    AnswerCitation(source_of(EXPERIENCE), "usługę"),
    AnswerText("a billing"),
    Raise(LLMError("upstream 529 at https://internal.example/v1 key=sk-secret")),
]


async def collect_until_error(
    steps: Sequence[Step],
    *,
    question: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    clock: FakeClock | None = None,
) -> list[AnswerEvent]:
    clock = clock or FakeClock()
    received: list[AnswerEvent] = []
    with pytest.raises(LLMError):
        async for event in record_llm_request(
            scripted(steps, clock),
            question=question,
            model=MODEL,
            sessionmaker=sessionmaker,
            clock=clock,
        ):
            received.append(event)
    return received


async def test_events_before_an_error_pass_through(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    received = await collect_until_error(ERROR_STEPS, question=question, sessionmaker=sessionmaker)

    assert received == ERROR_STEPS[:-1]


async def test_the_same_exception_propagates(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    error = LLMError("connection dropped")
    clock = FakeClock()

    with pytest.raises(LLMError) as raised:
        async for _ in record_llm_request(
            scripted([AnswerText("Partial"), Raise(error)], clock),
            question=question,
            model=MODEL,
            sessionmaker=sessionmaker,
            clock=clock,
        ):
            pass

    assert raised.value is error


async def test_an_error_still_commits_exactly_one_row_with_status_error(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect_until_error(ERROR_STEPS, question=question, sessionmaker=sessionmaker)

    (row,) = await rows_for(question, sessionmaker)
    assert row.status == RequestStatus.ERROR


async def test_error_row_stores_only_the_exception_class_name(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect_until_error(ERROR_STEPS, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).error == "LLMError"


async def test_error_row_keeps_the_partial_answer(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect_until_error(ERROR_STEPS, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).answer == "She built a billing"


async def test_error_row_has_zero_tokens_and_no_stop_reason(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect_until_error(ERROR_STEPS, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.input_tokens == 0
    assert row.output_tokens == 0
    assert row.cache_read_input_tokens == 0
    assert row.cache_write_5m_input_tokens == 0
    assert row.cache_write_1h_input_tokens == 0
    assert row.stop_reason is None
    assert row.sources == []


# Fail closed: a call that reached (or may have reached) the model is never logged at $0


async def test_error_after_started_is_logged_at_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect_until_error(ERROR_STEPS, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.cost_usd == MAX_COST
    assert isinstance(row.cost_usd, Decimal)


async def test_error_right_after_started_without_any_text_is_logged_at_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [started(), Raise(LLMError("connection refused"))]

    await collect_until_error(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).cost_usd == MAX_COST


async def test_error_after_started_with_nothing_retrieved_is_logged_at_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [started(retrieved=()), Raise(LLMError("dropped"))]

    await collect_until_error(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).cost_usd == MAX_COST


async def test_error_row_stores_the_max_cost_announced_by_started(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [started(max_cost_usd=Decimal("0.01234567")), Raise(LLMError("x"))]

    await collect_until_error(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).cost_usd == Decimal("0.01234567")


async def test_error_after_started_keeps_the_token_counts_at_zero(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [started(), AnswerText("Partial"), Raise(LLMError("dropped"))]

    await collect_until_error(steps, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert (row.input_tokens, row.output_tokens) == (0, 0)
    assert row.cost_usd == MAX_COST


async def test_error_before_started_is_logged_at_zero_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # e.g. a guardrail rejected the question: the model was never called
    await collect_until_error(
        [Raise(LLMError("rejected"))], question=question, sessionmaker=sessionmaker
    )

    row = await row_for(question, sessionmaker)
    assert row.cost_usd == Decimal(0)
    assert row.status == RequestStatus.ERROR


async def test_stream_ending_after_started_without_done_is_logged_at_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [started(), AnswerText("Partial")]

    await record(steps, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.ERROR
    assert row.error == "AnswerNotFinished"
    assert row.cost_usd == MAX_COST


async def test_finished_answer_stores_the_cost_from_done_not_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [started(max_cost_usd=Decimal("0.5")), AnswerText("Yes."), done()]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).cost_usd == cost_usd(MODEL, USAGE)


async def test_error_row_keeps_what_was_retrieved(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect_until_error(ERROR_STEPS, question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert [item["chunk_id"] for item in row.retrieved] == [11, 12]


async def test_error_before_any_event_records_an_empty_row(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    received = await collect_until_error(
        [Raise(LLMError("refused connection"))], question=question, sessionmaker=sessionmaker
    )

    row = await row_for(question, sessionmaker)
    assert received == []
    assert row.status == RequestStatus.ERROR
    assert row.answer == ""
    assert row.retrieved == []
    assert row.time_to_first_token_ms is None


async def test_error_row_records_timings_up_to_the_error(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock(100.0)
    steps: list[Step] = [
        started(),
        At(100.25),
        AnswerText("Partial"),
        At(100.75),
        Raise(LLMError("dropped")),
    ]

    await collect_until_error(steps, question=question, sessionmaker=sessionmaker, clock=clock)

    row = await row_for(question, sessionmaker)
    assert row.time_to_first_token_ms == 250
    assert row.duration_ms == 750


async def test_error_class_name_is_recorded_for_any_exception_type(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()

    with pytest.raises(RuntimeError):
        async for _ in record_llm_request(
            scripted([Raise(RuntimeError("password=hunter2"))], clock),
            question=question,
            model=MODEL,
            sessionmaker=sessionmaker,
            clock=clock,
        ):
            pass

    assert (await row_for(question, sessionmaker)).error == "RuntimeError"


# The consumer stopping early


async def test_consumer_closing_early_commits_a_cancelled_row(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    stream = record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    first = await anext(stream)
    await stream.aclose()

    (row,) = await rows_for(question, sessionmaker)
    assert first == FINISHED[0]
    assert row.status == RequestStatus.CANCELLED


async def test_cancelled_row_keeps_the_partial_answer_and_retrieved(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    stream = record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    await anext(stream)  # AnswerStarted
    await anext(stream)  # AnswerText("She built ")
    await stream.aclose()

    row = await row_for(question, sessionmaker)
    assert row.answer == "She built "
    assert [item["chunk_id"] for item in row.retrieved] == [11, 12]
    assert row.stop_reason is None


async def test_consumer_closing_after_started_is_logged_at_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    stream = record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    await anext(stream)  # AnswerStarted
    await anext(stream)  # AnswerText("She built ")
    await stream.aclose()

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.CANCELLED
    assert row.cost_usd == MAX_COST
    assert (row.input_tokens, row.output_tokens) == (0, 0)


async def test_consumer_closing_right_after_started_is_logged_at_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    stream = record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    await anext(stream)  # AnswerStarted only
    await stream.aclose()

    assert (await row_for(question, sessionmaker)).cost_usd == MAX_COST


# One row per call, in its own transaction


async def test_two_calls_record_two_rows(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert len(await rows_for(question, sessionmaker)) == 2


async def test_nothing_is_recorded_before_iteration_starts(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    stream = record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    rows_before = await rows_for(question, sessionmaker)
    _ = [event async for event in stream]

    assert rows_before == []
    assert len(await rows_for(question, sessionmaker)) == 1


async def test_row_is_committed_although_the_caller_rolls_back_its_own_transaction(
    question: str, sessionmaker: async_sessionmaker[AsyncSession], session: AsyncSession
) -> None:
    await session.execute(text("SELECT 1"))  # the caller has an open, uncommitted transaction

    await record(FINISHED, question=question, sessionmaker=sessionmaker)
    await session.rollback()

    async with sessionmaker() as reader:
        count = await reader.scalar(
            select(func.count())
            .select_from(LLMRequestRecord)
            .where(LLMRequestRecord.question == question)
        )
    assert count == 1


async def test_task_cancellation_inside_the_stream_commits_a_cancelled_row(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # A visitor closing the tab cancels the server task: CancelledError arrives mid-stream,
    # and the row must still be written rather than cancelled together with the task.
    started = FINISHED[0]
    assert isinstance(started, AnswerStarted)

    async def cancelled_midway() -> AsyncIterator[AnswerEvent]:
        yield started
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        async for _ in record_llm_request(
            cancelled_midway(), question=question, model=MODEL, sessionmaker=sessionmaker
        ):
            pass

    (row,) = await rows_for(question, sessionmaker)
    assert row.status == RequestStatus.CANCELLED


async def test_task_cancellation_after_started_is_logged_at_the_max_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async def cancelled_midway() -> AsyncIterator[AnswerEvent]:
        yield started()
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        async for _ in record_llm_request(
            cancelled_midway(), question=question, model=MODEL, sessionmaker=sessionmaker
        ):
            pass

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.CANCELLED
    assert row.cost_usd == MAX_COST


async def test_task_cancellation_before_started_is_logged_at_zero_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async def cancelled_at_once() -> AsyncIterator[AnswerEvent]:
        raise asyncio.CancelledError
        yield started()  # unreachable: makes this an async generator

    with pytest.raises(asyncio.CancelledError):
        async for _ in record_llm_request(
            cancelled_at_once(), question=question, model=MODEL, sessionmaker=sessionmaker
        ):
            pass

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.CANCELLED
    assert row.cost_usd == Decimal(0)


async def test_anyio_cancellation_mid_stream_still_commits_a_cancelled_row(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # Starlette streams responses under anyio: when the visitor disconnects, the response's
    # cancel scope is cancelled, and anyio re-delivers the cancellation at every await inside
    # it. The row must still be committed before the scope exits, not left to a background
    # task (a plain asyncio.shield only protects the inner task, the outer await is cancelled).
    never = asyncio.Event()

    async def slow_stream() -> AsyncIterator[AnswerEvent]:
        yield started()
        yield AnswerText("Partial")
        await never.wait()
        yield done()  # never reached: the model is still "writing" when the visitor leaves

    with anyio.CancelScope() as scope:
        recorded = record_llm_request(
            slow_stream(), question=question, model=MODEL, sessionmaker=sessionmaker
        )
        async with aclosing(recorded) as events:
            async for event in events:
                if isinstance(event, AnswerText):
                    scope.cancel()

    assert scope.cancelled_caught
    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.CANCELLED
    assert row.answer == "Partial"


# The error column: the class name, and the cause's class name when there is one


async def test_error_with_a_cause_stores_the_class_name_and_the_cause_class_name(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    try:
        raise LLMError("upstream failed") from TimeoutError("read timed out")
    except LLMError as caught:
        error = caught

    await collect_until_error([Raise(error)], question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).error == "LLMError(TimeoutError)"


async def test_error_with_only_an_implicit_context_stores_just_the_class_name(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    try:
        try:
            raise KeyError("missing")
        except KeyError:
            raise LLMError("while handling") from None
    except LLMError as caught:
        error = caught

    await collect_until_error([Raise(error)], question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).error == "LLMError"


# Rejections (e.g. a guardrail) are stored as "rejected", not as errors


class Rejected(Exception):
    """Stands in for a guardrail error: telemetry must not import guardrails."""


class RejectedForAReason(Rejected):
    pass


async def record_rejected(
    error: Exception,
    *,
    question: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    steps: Sequence[Step] = (),
) -> Exception:
    clock = FakeClock()
    with pytest.raises(type(error)) as raised:
        async for _ in record_llm_request(
            scripted([*steps, Raise(error)], clock),
            question=question,
            model=MODEL,
            sessionmaker=sessionmaker,
            clock=clock,
            rejected=(Rejected,),
        ):
            pass
    return raised.value


async def test_exception_of_a_rejected_type_is_stored_as_rejected_with_its_class_name(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record_rejected(Rejected(), question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert row.status == "rejected"
    assert row.error == "Rejected"


async def test_subclass_of_a_rejected_type_is_stored_as_rejected(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record_rejected(RejectedForAReason(), question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert row.error == "RejectedForAReason"


async def test_rejection_still_propagates_as_the_same_exception(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    error = Rejected()

    raised = await record_rejected(error, question=question, sessionmaker=sessionmaker)

    assert raised is error


async def test_rejection_before_started_is_logged_at_zero_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record_rejected(Rejected(), question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).cost_usd == Decimal(0)


async def test_other_exceptions_are_still_errors_when_rejected_types_are_given(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record_rejected(LLMError("dropped"), question=question, sessionmaker=sessionmaker)

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.ERROR
    assert row.error == "LLMError"


async def test_without_rejected_types_every_exception_is_an_error(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await collect_until_error(
        [Raise(LLMError("rejected?"))], question=question, sessionmaker=sessionmaker
    )

    assert (await row_for(question, sessionmaker)).status == RequestStatus.ERROR


# Closing right after the answer finished is not a cancellation


async def test_consumer_closing_right_after_done_records_the_finished_status_and_cost(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    stream = record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    async for event in stream:
        if isinstance(event, AnswerDone):
            break
    await stream.aclose()

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.OK
    assert row.cost_usd == cost_usd(MODEL, USAGE)
    assert row.error is None


async def test_consumer_closing_right_after_a_truncated_done_records_truncated(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    stream = record_llm_request(
        scripted([started(), AnswerText("..."), done(stop_reason="max_tokens")], clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    async for event in stream:
        if isinstance(event, AnswerDone):
            break
    await stream.aclose()

    assert (await row_for(question, sessionmaker)).status == RequestStatus.TRUNCATED


# Closing the recorder closes the stream it wraps


async def test_consumer_closing_early_closes_the_wrapped_stream_at_once(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    closed: list[bool] = []

    async def upstream() -> AsyncGenerator[AnswerEvent]:
        try:
            yield started()
            yield AnswerText("She built ")
            yield done()
        finally:
            closed.append(True)

    # Kept referenced here, so garbage collection can't be what closes it
    wrapped = upstream()
    stream = record_llm_request(wrapped, question=question, model=MODEL, sessionmaker=sessionmaker)

    await anext(stream)
    await stream.aclose()

    assert closed == [True]


# A failed save never hides the real outcome


class FailingSession:
    """A session whose database is down: every attempt to write fails."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def begin(self) -> "FailingSession":
        raise RuntimeError("db down")

    def add(self, instance: object) -> None:
        pass

    async def commit(self) -> None:
        raise RuntimeError("db down")


class FailingSessionmaker:
    def __call__(self) -> FailingSession:
        return FailingSession()

    def begin(self) -> FailingSession:
        raise RuntimeError("db down")


def failing_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return cast(async_sessionmaker[AsyncSession], FailingSessionmaker())


async def test_successful_stream_finishes_normally_when_saving_the_row_fails(
    question: str,
) -> None:
    clock = FakeClock()

    events = [
        event
        async for event in record_llm_request(
            scripted(FINISHED, clock),
            question=question,
            model=MODEL,
            sessionmaker=failing_sessionmaker(),
            clock=clock,
        )
    ]

    assert events == FINISHED


async def test_original_error_propagates_when_saving_the_row_fails(question: str) -> None:
    clock = FakeClock()
    error = LLMError("connection dropped")

    with pytest.raises(LLMError) as raised:
        async for _ in record_llm_request(
            scripted([started(), AnswerText("Partial"), Raise(error)], clock),
            question=question,
            model=MODEL,
            sessionmaker=failing_sessionmaker(),
            clock=clock,
        ):
            pass

    assert raised.value is error


async def test_failed_save_is_logged_at_error_level_without_the_question(
    question: str, caplog: pytest.LogCaptureFixture
) -> None:
    clock = FakeClock()
    caplog.set_level(logging.ERROR)

    async for _ in record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=failing_sessionmaker(),
        clock=clock,
    ):
        pass

    errors = [entry for entry in caplog.records if entry.levelno >= logging.ERROR]
    assert errors
    assert all(question not in entry.getMessage() for entry in errors)


# Personal contact data is masked before it is stored (the visitor still sees the real text)


@pytest.fixture
async def marker(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[str]:
    """A tag unique to the test, put inside questions that contain personal data.

    The stored question is masked, so it can't be found by equality: rows are found (and
    deleted afterwards) by this tag, which masking leaves alone.
    """
    tag = f"[{unique_tag()}]"
    try:
        yield tag
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.question.contains(tag))
            )


async def row_tagged(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> LLMRequestRecord:
    async with sessionmaker() as session:
        (row,) = await session.scalars(
            select(LLMRequestRecord).where(LLMRequestRecord.question.contains(marker))
        )
        return row


async def test_question_with_an_email_and_a_phone_is_stored_masked(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    question = f"Mój e-mail: jan.kowalski@example.pl, zadzwoń: +48 600 700 800. {marker}"

    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    row = await row_tagged(marker, sessionmaker)
    assert row.question == f"Mój e-mail: [email], zadzwoń: [phone]. {marker}"


async def test_answer_with_an_email_is_stored_masked(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [
        started(),
        AnswerText("Write to "),
        AnswerText("jane.doe@example.com"),
        AnswerText(" for details."),
        done(),
    ]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).answer == "Write to [email] for details."


async def test_answer_text_events_are_passed_through_unmasked(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [
        started(),
        AnswerText("Write to "),
        AnswerText("jane.doe@example.com"),
        AnswerText(" or call 600 700 800."),
        done(),
    ]

    events = await record(steps, question=question, sessionmaker=sessionmaker)

    assert events == steps
    assert [event.text for event in events if isinstance(event, AnswerText)] == [
        "Write to ",
        "jane.doe@example.com",
        " or call 600 700 800.",
    ]


async def test_email_split_across_two_text_deltas_is_masked_in_the_stored_answer(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [
        started(),
        AnswerText("Write to jane.doe@exa"),
        AnswerText("mple.com, please."),
        done(),
    ]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).answer == "Write to [email], please."


async def test_phone_split_across_text_deltas_is_masked_in_the_stored_answer(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    steps: list[Step] = [
        started(),
        AnswerText("Call +48 600"),
        AnswerText(" 700 "),
        AnswerText("800."),
        done(),
    ]

    await record(steps, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).answer == "Call [phone]."


async def test_partial_answer_of_a_failed_request_is_stored_masked(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    steps: list[Step] = [started(), AnswerText("Write to jane@example.com"), Raise(LLMError())]

    with pytest.raises(LLMError):
        async for _ in record_llm_request(
            scripted(steps, clock),
            question=question,
            model=MODEL,
            sessionmaker=sessionmaker,
            clock=clock,
        ):
            pass

    assert (await row_for(question, sessionmaker)).answer == "Write to [email]"


async def test_rejected_request_stores_the_masked_question(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    question = f"Call me at 600-700-800 or jane@example.com {marker}"

    await record_rejected(Rejected(), question=question, sessionmaker=sessionmaker)

    row = await row_tagged(marker, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert row.question == f"Call me at [phone] or [email] {marker}"


async def test_cancelled_request_stores_the_masked_question(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    question = f"Call me at 600-700-800 or jane@example.com {marker}"
    clock = FakeClock()
    stream = record_llm_request(
        scripted(FINISHED, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    await anext(stream)
    await stream.aclose()

    row = await row_tagged(marker, sessionmaker)
    assert row.status == RequestStatus.CANCELLED
    assert row.question == f"Call me at [phone] or [email] {marker}"


async def test_cancelled_request_stores_the_masked_partial_answer(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    clock = FakeClock()
    steps: list[Step] = [started(), AnswerText("Call +48 600 700 800 "), *FINISHED[1:]]
    stream = record_llm_request(
        scripted(steps, clock),
        question=question,
        model=MODEL,
        sessionmaker=sessionmaker,
        clock=clock,
    )

    await anext(stream)  # AnswerStarted
    await anext(stream)  # AnswerText with the phone number
    await stream.aclose()

    row = await row_for(question, sessionmaker)
    assert row.status == RequestStatus.CANCELLED
    assert row.answer == "Call [phone] "


# Origin: who asked


async def test_a_recorded_answer_comes_from_the_chat_by_default(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(FINISHED, question=question, sessionmaker=sessionmaker)

    assert (await row_for(question, sessionmaker)).origin == RequestOrigin.CHAT


async def test_a_recorded_answer_keeps_the_origin_it_was_given(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record(
        FINISHED, question=question, sessionmaker=sessionmaker, origin=RequestOrigin.EVAL_ANSWER
    )

    assert (await row_for(question, sessionmaker)).origin == RequestOrigin.EVAL_ANSWER


# record_llm_call: one finished call that isn't a visitor's answer (e.g. the eval judge)


async def test_record_llm_call_saves_one_row_with_its_cost_and_tokens(
    question: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await record_llm_call(
        sessionmaker,
        origin=RequestOrigin.EVAL_JUDGE,
        model=MODEL,
        prompt=question,
        output='{"refused": false}',
        status=RequestStatus.OK,
        stop_reason="end_turn",
        usage=Usage(input_tokens=1200, output_tokens=300),
        cost_usd=Decimal("0.00525"),
        duration_ms=1800,
    )

    row = await row_for(question, sessionmaker)
    assert row.origin == RequestOrigin.EVAL_JUDGE
    assert (row.model, row.status, row.stop_reason, row.error) == (MODEL, "ok", "end_turn", None)
    assert (row.input_tokens, row.output_tokens) == (1200, 300)
    assert row.cost_usd == Decimal("0.00525")
    assert row.duration_ms == 1800
    assert row.time_to_first_token_ms is None
    assert row.answer == '{"refused": false}'
    assert (row.retrieved, row.sources) == ([], [])


async def test_record_llm_call_masks_contact_data_in_prompt_and_output(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    prompt = f"Grade it [{unique_tag()}]: write to jane.doe@example.com"
    try:
        await record_llm_call(
            sessionmaker,
            origin=RequestOrigin.EVAL_JUDGE,
            model=MODEL,
            prompt=prompt,
            output="Call +48 600 700 800",
            status=RequestStatus.ERROR,
            error="invalid_output",
            usage=Usage(input_tokens=1, output_tokens=1),
            cost_usd=Decimal(0),
            duration_ms=10,
        )
        masked = prompt.replace("jane.doe@example.com", "[email]")
        row = await row_for(masked, sessionmaker)
        assert row.answer == "Call [phone]"
        assert row.error == "invalid_output"
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.question.like("Grade it [%"))
            )
