"""stream_answer: a prepared request → model → grounded, priced answer events, with no database."""

from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from decimal import Decimal

import pytest

from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
    PreparedAnswer,
    Source,
    build_request,
    stream_answer,
)
from app.modules.llm import (
    DEFAULT_MODEL,
    CitationDelta,
    Completed,
    FakeLLMProvider,
    LLMError,
    LLMEvent,
    LLMRequest,
    TextDelta,
    Usage,
    cost_usd,
    estimate_max_cost_usd,
)
from app.modules.retrieval import SearchResult

OWNER = "Jane Doe"
QUESTION = "Czy zbudowała usługę płatności?"
SONNET = "claude-sonnet-5-5"
USAGE = Usage(input_tokens=1200, output_tokens=80)

EXPERIENCE = SearchResult(
    chunk_id=12,
    source="content",
    document_path="cv.md",
    heading_path=("Jane Doe", "Doświadczenie"),
    content="Zbudowała usługę płatności w Łodzi.",
    score=0.75,
)
SKILLS = SearchResult(
    chunk_id=11,
    source="content",
    document_path="cv.md",
    heading_path=("Jane Doe", "Skills"),
    content="Python, PostgreSQL, TypeScript.",
    score=0.5,
)


def prepared(
    results: Sequence[SearchResult] = (EXPERIENCE, SKILLS), *, model: str = DEFAULT_MODEL
) -> PreparedAnswer:
    """A prepared answer built by hand: no session, no retrieval."""
    request = build_request(QUESTION, results, model=model, owner_name=OWNER)
    return PreparedAnswer(request=request, results=tuple(results))


def source_of(result: SearchResult) -> Source:
    return Source(result.chunk_id, result.document_path, result.heading_path)


def cite(result: SearchResult, cited_text: str = "cited") -> CitationDelta:
    return CitationDelta(source=f"chunk:{result.chunk_id}", cited_text=cited_text)


def completed(stop_reason: str = "end_turn") -> Completed:
    return Completed(usage=USAGE, stop_reason=stop_reason)


async def collect(events: AsyncIterator[AnswerEvent]) -> list[AnswerEvent]:
    return [event async for event in events]


# The request and the first event


async def test_stream_answer_sends_exactly_the_prepared_request() -> None:
    answer = prepared()
    llm = FakeLLMProvider([TextDelta("Tak."), completed()])

    await collect(stream_answer(answer, llm))

    assert llm.requests == [answer.request]


async def test_stream_answer_starts_with_the_retrieved_results_and_the_max_cost() -> None:
    answer = prepared()
    llm = FakeLLMProvider([TextDelta("Tak."), completed()])

    events = await collect(stream_answer(answer, llm))

    assert events[0] == AnswerStarted(
        retrieved=(EXPERIENCE, SKILLS), max_cost_usd=estimate_max_cost_usd(answer.request)
    )


async def test_stream_answer_yields_started_even_when_the_model_fails_at_once() -> None:
    answer = prepared()
    llm = FakeLLMProvider([], error=LLMError("connection refused"))
    received: list[AnswerEvent] = []

    with pytest.raises(LLMError):
        async for event in stream_answer(answer, llm):
            received.append(event)

    assert received == [
        AnswerStarted(
            retrieved=(EXPERIENCE, SKILLS), max_cost_usd=estimate_max_cost_usd(answer.request)
        )
    ]


async def test_stream_answer_with_nothing_retrieved_still_streams() -> None:
    llm = FakeLLMProvider([TextDelta("Nie wiem."), completed()])

    events = await collect(stream_answer(prepared(()), llm))

    assert isinstance(events[0], AnswerStarted)
    assert events[0].retrieved == ()
    assert events[1:-1] == [AnswerText("Nie wiem.")]
    assert isinstance(events[-1], AnswerDone)


# What the model streams


async def test_text_and_grounded_citations_keep_their_order() -> None:
    llm = FakeLLMProvider(
        [
            TextDelta("Zbudowała "),
            cite(EXPERIENCE, "usługę płatności"),
            TextDelta("usługę płatności."),
            completed(),
        ]
    )

    events = await collect(stream_answer(prepared(), llm))

    assert events[1:-1] == [
        AnswerText("Zbudowała "),
        AnswerCitation(source_of(EXPERIENCE), "usługę płatności"),
        AnswerText("usługę płatności."),
    ]


async def test_citation_of_a_chunk_that_was_not_prepared_is_dropped() -> None:
    llm = FakeLLMProvider([TextDelta("Yes."), cite(SKILLS), completed()])

    events = await collect(stream_answer(prepared((EXPERIENCE,)), llm))

    assert events[1:-1] == [AnswerText("Yes.")]
    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert done.sources == ()


async def test_citation_with_a_source_that_is_not_a_chunk_id_is_dropped() -> None:
    llm = FakeLLMProvider([CitationDelta("https://evil.example", "x"), completed()])

    events = await collect(stream_answer(prepared(), llm))

    assert events[1:-1] == []


async def test_done_lists_each_cited_source_once_in_order_of_first_citation() -> None:
    llm = FakeLLMProvider([cite(SKILLS), cite(EXPERIENCE), cite(SKILLS), completed()])

    events = await collect(stream_answer(prepared(), llm))

    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert done.sources == (source_of(SKILLS), source_of(EXPERIENCE))


def pinned_profile() -> SearchResult:
    """A chunk sent because its section is pinned, not because it matched the question."""
    return SearchResult(
        chunk_id=10,
        source="content",
        document_path="cv.md",
        heading_path=("Jane Doe", "Profil"),
        content="Inżynierka z ośmioletnim doświadczeniem.",
        score=0.05,
        pinned=True,
    )


async def test_citation_of_a_pinned_chunk_becomes_a_source() -> None:
    profile = pinned_profile()
    llm = FakeLLMProvider([cite(profile, "osiem lat"), completed()])

    events = await collect(stream_answer(prepared((profile, EXPERIENCE)), llm))

    assert events[1:-1] == [AnswerCitation(source_of(profile), "osiem lat")]
    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert done.sources == (source_of(profile),)


async def test_done_carries_the_model_usage_cost_and_stop_reason() -> None:
    llm = FakeLLMProvider([TextDelta("..."), completed(stop_reason="max_tokens")])

    events = await collect(stream_answer(prepared(model=SONNET), llm))

    assert events[-1] == AnswerDone(
        model=SONNET,
        usage=USAGE,
        cost_usd=cost_usd(SONNET, USAGE),
        stop_reason="max_tokens",
        sources=(),
    )


async def test_done_cost_is_a_decimal() -> None:
    events = await collect(stream_answer(prepared(), FakeLLMProvider([completed()])))

    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert isinstance(done.cost_usd, Decimal)


async def test_model_error_mid_stream_propagates_after_the_events_before_it() -> None:
    error = LLMError("connection dropped")
    llm = FakeLLMProvider([TextDelta("Partial")], error=error)
    received: list[AnswerEvent] = []

    with pytest.raises(LLMError) as raised:
        async for event in stream_answer(prepared(), llm):
            received.append(event)

    assert raised.value is error
    assert received[1:] == [AnswerText("Partial")]
    assert not any(isinstance(event, AnswerDone) for event in received)


# Closing the consumer closes the model stream


class FlagLLM:
    """A model stream that records, in its `finally`, that it was closed.

    It keeps a reference to every stream it returns, so garbage collection can never close
    one: only an explicit close travelling down from the consumer sets the flag.
    """

    def __init__(self, events: Sequence[LLMEvent]) -> None:
        self._events = tuple(events)
        self.closed = False
        self.streams: list[AsyncGenerator[LLMEvent]] = []

    def stream(self, request: LLMRequest) -> AsyncGenerator[LLMEvent]:
        stream = self._stream()
        self.streams.append(stream)
        return stream

    async def _stream(self) -> AsyncGenerator[LLMEvent]:
        try:
            for event in self._events:
                yield event
        finally:
            self.closed = True


async def test_closing_the_answer_stream_closes_the_model_stream_at_once() -> None:
    llm = FlagLLM([TextDelta("Zbudowała "), TextDelta("usługę."), completed()])
    stream = stream_answer(prepared(), llm)

    await anext(stream)  # AnswerStarted
    await anext(stream)  # AnswerText: the model stream is now open
    await stream.aclose()

    assert llm.closed


# The prepared answer


def test_prepared_answer_is_immutable() -> None:
    answer = prepared()

    with pytest.raises(AttributeError):
        answer.results = ()  # pyright: ignore[reportAttributeAccessIssue]
