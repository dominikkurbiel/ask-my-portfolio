"""Server-Sent Events: answer events → the text/event-stream chunks the browser reads."""

import json
import logging
import uuid
from collections.abc import AsyncIterator, Sequence
from decimal import Decimal

import pytest

from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
    Source,
)
from app.modules.chat import MAX_BODY_QUESTION_CHARS, format_sse, to_sse
from app.modules.guardrails import (
    MAX_QUESTION_CHARS,
    AssistantDisabledError,
    BudgetExceededError,
    EmptyQuestionError,
    GuardrailError,
    QuestionTooLongError,
)
from app.modules.llm import DEFAULT_MODEL, IncompleteStreamError, LLMError, Usage, cost_usd
from app.modules.retrieval import SearchResult

INTERNALS = "sk-secret https://internal"

USAGE = Usage(input_tokens=1234, output_tokens=567)

EXPERIENCE = SearchResult(
    chunk_id=4242,
    source="content",
    document_path="cv.md",
    heading_path=("Jane Doe", "Doświadczenie"),
    content="Zbudowała usługę płatności w Łodzi.",
    score=0.8765,
)
SKILLS = SearchResult(
    chunk_id=4343,
    source="content",
    document_path="cv.md",
    heading_path=("Jane Doe", "Skills"),
    content="Python, PostgreSQL, TypeScript.",
    score=0.5432,
)


def source_of(result: SearchResult) -> Source:
    return Source(result.chunk_id, result.document_path, result.heading_path)


STARTED = AnswerStarted(retrieved=(EXPERIENCE, SKILLS), max_cost_usd=Decimal("0.00051234"))
DONE = AnswerDone(
    model=DEFAULT_MODEL,
    usage=USAGE,
    cost_usd=cost_usd(DEFAULT_MODEL, USAGE),
    stop_reason="end_turn",
    sources=(source_of(EXPERIENCE), source_of(SKILLS)),
)


async def stream(
    events: Sequence[AnswerEvent], error: Exception | None = None
) -> AsyncIterator[AnswerEvent]:
    for event in events:
        yield event
    if error is not None:
        raise error


async def chunks_of(events: Sequence[AnswerEvent], error: Exception | None = None) -> list[str]:
    return [chunk async for chunk in to_sse(stream(events, error))]


def parse(chunks: Sequence[str]) -> list[tuple[str, dict[str, object]]]:
    """The (event name, data) pairs of an SSE body."""
    body = "".join(chunks)
    assert body.endswith("\n\n")
    parsed: list[tuple[str, dict[str, object]]] = []
    for block in body.removesuffix("\n\n").split("\n\n"):
        event_line, data_line = block.split("\n")
        assert event_line.startswith("event: ")
        assert data_line.startswith("data: ")
        parsed.append((event_line.removeprefix("event: "), json.loads(data_line[6:])))
    return parsed


async def events_of(
    events: Sequence[AnswerEvent], error: Exception | None = None
) -> list[tuple[str, dict[str, object]]]:
    return parse(await chunks_of(events, error))


# format_sse


def test_format_sse_writes_the_event_line_the_data_line_and_a_blank_line() -> None:
    chunk = format_sse("text", {"text": "Hello"})

    assert chunk == 'event: text\ndata: {"text":"Hello"}\n\n'


def test_format_sse_writes_compact_json() -> None:
    chunk = format_sse("done", {"sources": [], "stop_reason": "end_turn"})

    assert chunk == 'event: done\ndata: {"sources":[],"stop_reason":"end_turn"}\n\n'


def test_format_sse_keeps_polish_characters_as_they_are() -> None:
    chunk = format_sse("text", {"text": "Zbudowała usługę płatności, ąęśćżźńół"})

    assert "Zbudowała usługę płatności, ąęśćżźńół" in chunk
    assert "\\u" not in chunk


def test_format_sse_keeps_a_newline_inside_a_value_on_one_data_line() -> None:
    chunk = format_sse("text", {"text": "first line\nsecond line\r\nthird"})

    event_line, data_line, *rest = chunk.split("\n")
    assert event_line == "event: text"
    assert rest == ["", ""]
    assert json.loads(data_line.removeprefix("data: ")) == {
        "text": "first line\nsecond line\r\nthird"
    }


def test_format_sse_data_round_trips_through_json() -> None:
    data: dict[str, object] = {"source": {"document_path": "cv.md", "heading_path": ["A", "B"]}}

    chunk = format_sse("citation", data)

    assert parse([chunk]) == [("citation", data)]


# Mapping answer events


async def test_started_alone_sends_nothing() -> None:
    chunks = await chunks_of([STARTED])

    assert "".join(chunks) == ""


async def test_an_empty_stream_sends_nothing() -> None:
    chunks = await chunks_of([])

    assert chunks == []


async def test_text_becomes_a_text_event() -> None:
    events = await events_of([AnswerText("Zbudowała usługę płatności.")])

    assert events == [("text", {"text": "Zbudowała usługę płatności."})]


async def test_citation_becomes_a_citation_event_with_the_path_and_heading() -> None:
    citation = AnswerCitation(source_of(EXPERIENCE), "usługę płatności")

    events = await events_of([citation])

    assert events == [
        (
            "citation",
            {
                "source": {"document_path": "cv.md", "heading_path": ["Jane Doe", "Doświadczenie"]},
                "cited_text": "usługę płatności",
            },
        )
    ]


async def test_done_becomes_a_done_event_with_the_sources_and_stop_reason() -> None:
    events = await events_of([DONE])

    assert events == [
        (
            "done",
            {
                "sources": [
                    {"document_path": "cv.md", "heading_path": ["Jane Doe", "Doświadczenie"]},
                    {"document_path": "cv.md", "heading_path": ["Jane Doe", "Skills"]},
                ],
                "stop_reason": "end_turn",
            },
        )
    ]


async def test_done_carries_the_request_id_when_one_is_given() -> None:
    request_id = uuid.uuid4()

    chunks = [chunk async for chunk in to_sse(stream([DONE]), request_id=request_id)]

    ((name, data),) = parse(chunks)
    assert name == "done"
    assert data["request_id"] == str(request_id)


async def test_done_has_no_request_id_when_none_is_given() -> None:
    ((_, data),) = await events_of([DONE])

    assert "request_id" not in data


async def test_done_without_sources_sends_an_empty_list() -> None:
    done = AnswerDone(
        model=DEFAULT_MODEL,
        usage=USAGE,
        cost_usd=cost_usd(DEFAULT_MODEL, USAGE),
        stop_reason="max_tokens",
        sources=(),
    )

    events = await events_of([done])

    assert events == [("done", {"sources": [], "stop_reason": "max_tokens"})]


async def test_events_keep_their_order() -> None:
    answer: list[AnswerEvent] = [
        STARTED,
        AnswerText("She built "),
        AnswerCitation(source_of(EXPERIENCE), "usługę płatności"),
        AnswerText("a billing service"),
        AnswerCitation(source_of(SKILLS), "Python"),
        AnswerText(" in Python."),
        DONE,
    ]

    events = await events_of(answer)

    assert [name for name, _ in events] == [
        "text",
        "citation",
        "text",
        "citation",
        "text",
        "done",
    ]
    texts = [data["text"] for name, data in events if name == "text"]
    assert texts == ["She built ", "a billing service", " in Python."]


async def test_each_chunk_is_one_complete_event() -> None:
    chunks = await chunks_of([STARTED, AnswerText("a"), AnswerText("b"), DONE])

    assert len(chunks) == 3
    assert all(chunk.startswith("event: ") and chunk.endswith("\n\n") for chunk in chunks)


# What is never sent to the browser


async def test_cost_usage_ids_and_retrieved_chunks_are_never_sent() -> None:
    answer: list[AnswerEvent] = [
        STARTED,
        AnswerText("She built a billing service."),
        AnswerCitation(source_of(EXPERIENCE), "usługę płatności"),
        DONE,
    ]

    body = "".join(await chunks_of(answer))

    for key in (
        "cost",
        "cost_usd",
        "max_cost_usd",
        "usage",
        "input_tokens",
        "output_tokens",
        "chunk_id",
        "retrieved",
        "score",
    ):
        assert f'"{key}"' not in body
    for value in (
        str(DONE.cost_usd),
        "0.00051234",
        "1234",
        "567",
        "4242",
        "4343",
        "0.8765",
        "0.5432",
        EXPERIENCE.content,
        SKILLS.content,
    ):
        assert value not in body


# Errors: one final "error" event, and the stream ends normally


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (AssistantDisabledError(), "assistant_disabled"),
        (EmptyQuestionError(), "empty_question"),
        (QuestionTooLongError(), "question_too_long"),
        (BudgetExceededError(), "budget_exceeded"),
    ],
)
async def test_a_guardrail_error_becomes_an_error_event_with_its_code(
    error: GuardrailError, code: str
) -> None:
    events = await events_of([], error)

    assert events == [("error", {"code": code})]


async def test_a_custom_guardrail_subclass_sends_its_own_code() -> None:
    class RateLimitedError(GuardrailError):
        code = "rate_limited"

    events = await events_of([], RateLimitedError())

    assert events == [("error", {"code": "rate_limited"})]


async def test_an_llm_error_becomes_model_unavailable() -> None:
    events = await events_of([STARTED], LLMError(INTERNALS))

    assert events == [("error", {"code": "model_unavailable"})]


async def test_a_subclass_of_llm_error_becomes_model_unavailable() -> None:
    events = await events_of([STARTED], IncompleteStreamError(INTERNALS))

    assert events == [("error", {"code": "model_unavailable"})]


async def test_any_other_exception_becomes_internal_error() -> None:
    events = await events_of([STARTED], RuntimeError(INTERNALS))

    assert events == [("error", {"code": "internal_error"})]


async def test_an_unexpected_exception_is_logged_at_error_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.ERROR)

    await chunks_of([STARTED], RuntimeError(INTERNALS))

    assert [entry for entry in caplog.records if entry.levelno >= logging.ERROR]


@pytest.mark.parametrize(
    "error",
    [
        GuardrailError(INTERNALS),
        BudgetExceededError(INTERNALS),
        LLMError(INTERNALS),
        ValueError(INTERNALS),
    ],
)
async def test_the_error_event_never_contains_the_exception_message(error: Exception) -> None:
    chunks = await chunks_of([STARTED, AnswerText("Partial")], error)

    assert chunks
    for chunk in chunks:
        assert "sk-secret" not in chunk
        assert "https://internal" not in chunk


@pytest.mark.parametrize(
    "error", [BudgetExceededError(), LLMError(INTERNALS), RuntimeError(INTERNALS)]
)
async def test_an_error_ends_the_stream_without_raising(error: Exception) -> None:
    chunks = await chunks_of([STARTED], error)

    assert parse(chunks)[-1][0] == "error"


async def test_text_sent_before_an_error_comes_first_then_the_error() -> None:
    answer: list[AnswerEvent] = [
        STARTED,
        AnswerText("She built "),
        AnswerCitation(source_of(EXPERIENCE), "usługę płatności"),
        AnswerText("a billing"),
    ]

    events = await events_of(answer, LLMError(INTERNALS))

    assert events == [
        ("text", {"text": "She built "}),
        (
            "citation",
            {
                "source": {"document_path": "cv.md", "heading_path": ["Jane Doe", "Doświadczenie"]},
                "cited_text": "usługę płatności",
            },
        ),
        ("text", {"text": "a billing"}),
        ("error", {"code": "model_unavailable"}),
    ]


async def test_only_one_error_event_is_sent() -> None:
    events = await events_of([STARTED, AnswerText("a")], LLMError(INTERNALS))

    assert [name for name, _ in events].count("error") == 1


# The request body limit


def test_body_limit_is_2000_characters() -> None:
    assert MAX_BODY_QUESTION_CHARS == 2000


def test_body_limit_is_above_the_guardrail_limit() -> None:
    # The body cap only stops abuse; the guardrail (after stripping) gives the real message
    assert MAX_BODY_QUESTION_CHARS > MAX_QUESTION_CHARS
