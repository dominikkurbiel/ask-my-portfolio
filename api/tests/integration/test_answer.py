"""Answering a question: retrieve chunks, ask the model, stream a grounded answer with sources."""

from collections.abc import AsyncIterator, Sequence
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.answering import (
    DEFAULT_MAX_TOKENS,
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
    Source,
    answer,
    build_request,
)
from app.modules.embeddings import FakeEmbedder
from app.modules.ingestion import EMBEDDING_DIMENSIONS, SourceFile, index_documents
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
from app.modules.retrieval import DEFAULT_LIMIT, EmptyQueryError, SearchResult, search_chunks

pytestmark = pytest.mark.integration

OWNER = "Jane Doe"
QUESTION = "Did she build a billing service for payments?"

CV = (
    "# Jane Doe\n\n"
    "Software engineer from Łódź.\n\n"
    "## Experience\n\n"
    "Built a billing service handling payments and retries.\n\n"
    "## Skills\n\n"
    "Python, PostgreSQL, TypeScript.\n"
)
ABOUT = (
    "# About\n\nLubię gęste, dobrze przetestowane systemy.\n\n## Hobbies\n\nClimbing and chess.\n"
)

USAGE = Usage(input_tokens=1200, output_tokens=80)


def completed(usage: Usage = USAGE, stop_reason: str = "end_turn") -> Completed:
    return Completed(usage=usage, stop_reason=stop_reason)


def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)


async def index_sample(session: AsyncSession) -> None:
    await index_documents(
        session,
        embedder(),
        source="content",
        files=[SourceFile(path="cv.md", text=CV), SourceFile(path="about.md", text=ABOUT)],
    )


async def retrieve(
    session: AsyncSession, question: str = QUESTION, limit: int = DEFAULT_LIMIT
) -> list[SearchResult]:
    """What the answer service should retrieve for the question: used to script citations."""
    return await search_chunks(session, embedder(), question, limit=limit)


def source_of(result: SearchResult) -> Source:
    return Source(
        chunk_id=result.chunk_id,
        document_path=result.document_path,
        heading_path=result.heading_path,
    )


def cite(result: SearchResult, cited_text: str = "cited") -> CitationDelta:
    return CitationDelta(source=f"chunk:{result.chunk_id}", cited_text=cited_text)


async def collect(events: AsyncIterator[AnswerEvent]) -> list[AnswerEvent]:
    return [event async for event in events]


async def run(
    session: AsyncSession,
    llm_events: Sequence[LLMEvent],
    *,
    question: str = QUESTION,
    limit: int = DEFAULT_LIMIT,
    model: str = DEFAULT_MODEL,
) -> tuple[list[AnswerEvent], FakeLLMProvider]:
    llm = FakeLLMProvider(llm_events)
    events = await collect(
        answer(
            question,
            session=session,
            embedder=embedder(),
            llm=llm,
            owner_name=OWNER,
            limit=limit,
            model=model,
        )
    )
    return events, llm


def started_for(results: Sequence[SearchResult], llm: FakeLLMProvider) -> AnswerStarted:
    """The AnswerStarted expected for the request the fake model received."""
    (request,) = llm.requests
    return AnswerStarted(retrieved=tuple(results), max_cost_usd=estimate_max_cost_usd(request))


def started_of(events: Sequence[AnswerEvent]) -> AnswerStarted:
    first = events[0]
    assert isinstance(first, AnswerStarted)
    return first


def between(events: Sequence[AnswerEvent]) -> list[AnswerEvent]:
    """The events after AnswerStarted and before AnswerDone: what came from the model."""
    assert isinstance(events[0], AnswerStarted)
    assert isinstance(events[-1], AnswerDone)
    return list(events[1:-1])


def done_of(events: Sequence[AnswerEvent]) -> AnswerDone:
    last = events[-1]
    assert isinstance(last, AnswerDone)
    return last


# The request sent to the model


async def test_answer_sends_one_request_built_from_the_retrieved_chunks(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session)
    llm = FakeLLMProvider([TextDelta("Yes."), completed()])

    await collect(
        answer(
            QUESTION,
            session=session,
            embedder=embedder(),
            llm=llm,
            owner_name=OWNER,
            owner_rules="Never discuss salary.",
            max_tokens=300,
        )
    )

    assert llm.requests == [
        build_request(
            QUESTION,
            results,
            model=DEFAULT_MODEL,
            owner_name=OWNER,
            owner_rules="Never discuss salary.",
            max_tokens=300,
        )
    ]


async def test_answer_uses_default_limit_and_max_tokens(session: AsyncSession) -> None:
    await index_sample(session)
    results = await retrieve(session, limit=DEFAULT_LIMIT)

    _, llm = await run(session, [completed()])

    assert llm.requests == [
        build_request(
            QUESTION,
            results,
            model=DEFAULT_MODEL,
            owner_name=OWNER,
            max_tokens=DEFAULT_MAX_TOKENS,
        )
    ]


async def test_answer_honours_the_retrieval_limit(session: AsyncSession) -> None:
    await index_sample(session)
    (best,) = await retrieve(session, limit=1)

    _, llm = await run(session, [completed()], limit=1)

    (request,) = llm.requests
    assert [document.source for document in request.documents] == [f"chunk:{best.chunk_id}"]


async def test_polish_question_is_passed_to_retrieval_and_the_model(
    session: AsyncSession,
) -> None:
    question = "Czy lubi gęste, dobrze przetestowane systemy?"
    await index_sample(session)
    results = await retrieve(session, question=question)

    _, llm = await run(session, [completed()], question=question)

    assert llm.requests == [build_request(question, results, model=DEFAULT_MODEL, owner_name=OWNER)]


# Streaming text


async def test_text_deltas_become_answer_text_in_order(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(
        session, [TextDelta("Yes, "), TextDelta("she built "), TextDelta("it."), completed()]
    )

    assert between(events) == [AnswerText("Yes, "), AnswerText("she built "), AnswerText("it.")]


# Citations


async def test_citation_of_a_sent_chunk_becomes_answer_citation_with_its_source(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    best = (await retrieve(session))[0]

    events, _ = await run(
        session,
        [TextDelta("Yes."), cite(best, "Built a billing service handling payments"), completed()],
    )

    assert between(events)[1] == AnswerCitation(
        source=source_of(best), cited_text="Built a billing service handling payments"
    )


async def test_citation_source_carries_document_path_and_heading_path(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session)
    experience = next(r for r in results if r.heading_path == ("Jane Doe", "Experience"))

    events, _ = await run(session, [cite(experience), completed()])

    citation = between(events)[0]
    assert isinstance(citation, AnswerCitation)
    assert citation.source == Source(
        chunk_id=experience.chunk_id,
        document_path="cv.md",
        heading_path=("Jane Doe", "Experience"),
    )


async def test_citation_of_an_unknown_chunk_id_is_dropped(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(
        session,
        [TextDelta("Yes."), CitationDelta("chunk:999999", "made up"), completed()],
    )

    assert between(events) == [AnswerText("Yes.")]
    assert done_of(events).sources == ()


async def test_citation_of_a_stored_chunk_that_was_not_sent_is_dropped(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session)
    sent, not_sent = results[0], results[1]

    events, _ = await run(
        session, [TextDelta("Yes."), cite(not_sent), cite(sent), completed()], limit=1
    )

    assert between(events) == [AnswerText("Yes."), AnswerCitation(source_of(sent), "cited")]
    assert done_of(events).sources == (source_of(sent),)


@pytest.mark.parametrize(
    "source",
    ["https://evil.example", "chunk:", "chunk:abc", "", "42", "chunk:-1", "chunk: 1"],
)
async def test_citation_with_a_source_that_is_not_a_sent_chunk_is_dropped(
    session: AsyncSession, source: str
) -> None:
    await index_sample(session)

    events, _ = await run(session, [CitationDelta(source, "anything"), completed()])

    assert between(events) == []
    assert done_of(events).sources == ()


async def test_text_and_citations_keep_their_relative_order(session: AsyncSession) -> None:
    await index_sample(session)
    first, second = (await retrieve(session))[:2]

    events, _ = await run(
        session,
        [
            TextDelta("She built a billing service"),
            cite(first, "billing"),
            TextDelta(" and likes"),
            TextDelta(" climbing."),
            cite(second, "climbing"),
            completed(),
        ],
    )

    assert between(events) == [
        AnswerText("She built a billing service"),
        AnswerCitation(source_of(first), "billing"),
        AnswerText(" and likes"),
        AnswerText(" climbing."),
        AnswerCitation(source_of(second), "climbing"),
    ]


# Announcing what was retrieved


async def test_answer_starts_with_started_listing_the_retrieved_chunks(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session)

    events, llm = await run(session, [TextDelta("Yes."), completed()])

    assert events[0] == started_for(results, llm)


async def test_answer_yields_exactly_one_started_event(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(session, [TextDelta("Yes, "), TextDelta("she did."), completed()])

    assert sum(isinstance(event, AnswerStarted) for event in events) == 1


async def test_started_matches_the_documents_sent_to_the_model_in_order(
    session: AsyncSession,
) -> None:
    await index_sample(session)

    events, llm = await run(session, [completed()])

    (request,) = llm.requests
    retrieved = started_of(events).retrieved
    assert len(retrieved) == len(request.documents)
    assert [f"chunk:{result.chunk_id}" for result in retrieved] == [
        document.source for document in request.documents
    ]


async def test_started_keeps_the_scores_of_the_retrieved_chunks(session: AsyncSession) -> None:
    await index_sample(session)
    results = await retrieve(session)

    events, _ = await run(session, [completed()])

    assert [r.score for r in started_of(events).retrieved] == [r.score for r in results]


async def test_started_honours_the_retrieval_limit(session: AsyncSession) -> None:
    await index_sample(session)
    (best,) = await retrieve(session, limit=1)

    events, _ = await run(session, [completed()], limit=1)

    assert started_of(events).retrieved == (best,)


async def test_started_is_empty_when_nothing_is_indexed(session: AsyncSession) -> None:
    events, llm = await run(session, [TextDelta("I don't know."), completed()])

    assert started_of(events) == started_for((), llm)


async def test_started_comes_before_a_citation_the_model_sends_first(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    best = (await retrieve(session))[0]

    events, _ = await run(session, [cite(best), TextDelta("Yes."), completed()])

    assert isinstance(events[0], AnswerStarted)
    assert events[1] == AnswerCitation(source_of(best), "cited")


async def test_started_is_yielded_even_when_the_llm_fails_at_once(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session)
    llm = FakeLLMProvider([], error=LLMError("connection refused"))
    received: list[AnswerEvent] = []

    with pytest.raises(LLMError, match="connection refused"):
        async for event in answer(
            QUESTION, session=session, embedder=embedder(), llm=llm, owner_name=OWNER
        ):
            received.append(event)

    assert received == [started_for(results, llm)]


# The cost ceiling announced before the model is called (logged if the call fails)


async def test_started_carries_the_max_cost_of_the_request_sent_to_the_model(
    session: AsyncSession,
) -> None:
    await index_sample(session)

    events, llm = await run(session, [TextDelta("Yes."), completed()])

    assert started_of(events).max_cost_usd == estimate_max_cost_usd(llm.requests[0])


async def test_started_max_cost_is_a_positive_decimal(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(session, [completed()])

    max_cost = started_of(events).max_cost_usd
    assert isinstance(max_cost, Decimal)
    assert max_cost > 0


async def test_started_max_cost_uses_the_prices_of_the_chosen_model(
    session: AsyncSession,
) -> None:
    await index_sample(session)

    haiku, _ = await run(session, [completed()], model=DEFAULT_MODEL)
    sonnet, llm = await run(session, [completed()], model="claude-sonnet-5-5")

    assert started_of(sonnet).max_cost_usd == estimate_max_cost_usd(llm.requests[0])
    assert started_of(sonnet).max_cost_usd > started_of(haiku).max_cost_usd


async def test_started_max_cost_is_known_even_when_the_llm_fails_at_once(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    llm = FakeLLMProvider([], error=LLMError("connection refused"))
    received: list[AnswerEvent] = []

    with pytest.raises(LLMError):
        async for event in answer(
            QUESTION, session=session, embedder=embedder(), llm=llm, owner_name=OWNER
        ):
            received.append(event)

    assert started_of(received).max_cost_usd == estimate_max_cost_usd(llm.requests[0])


# The final event


async def test_answer_ends_with_exactly_one_done_event(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(session, [TextDelta("Yes."), completed()])

    assert isinstance(events[-1], AnswerDone)
    assert sum(isinstance(event, AnswerDone) for event in events) == 1


async def test_done_carries_model_usage_cost_and_stop_reason(session: AsyncSession) -> None:
    await index_sample(session)
    usage = Usage(input_tokens=1500, output_tokens=120, cache_read_input_tokens=900)

    events, _ = await run(session, [TextDelta("Yes."), completed(usage, "max_tokens")])

    done = done_of(events)
    assert done.model == DEFAULT_MODEL
    assert done.usage == usage
    assert done.cost_usd == cost_usd(DEFAULT_MODEL, usage)
    assert done.stop_reason == "max_tokens"


async def test_done_lists_cited_sources_in_order_of_first_citation(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    first, second = (await retrieve(session))[:2]

    events, _ = await run(session, [cite(second), cite(first), completed()])

    assert done_of(events).sources == (source_of(second), source_of(first))


async def test_done_lists_a_source_cited_twice_only_once(session: AsyncSession) -> None:
    await index_sample(session)
    first, second = (await retrieve(session))[:2]

    events, _ = await run(
        session,
        [cite(first, "a"), cite(second, "b"), cite(first, "c"), completed()],
    )

    assert done_of(events).sources == (source_of(first), source_of(second))


async def test_every_citation_is_streamed_even_when_its_source_repeats(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    best = (await retrieve(session))[0]

    events, _ = await run(session, [cite(best, "a"), cite(best, "b"), completed()])

    assert between(events) == [
        AnswerCitation(source_of(best), "a"),
        AnswerCitation(source_of(best), "b"),
    ]


async def test_done_has_no_sources_when_nothing_was_cited(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(session, [TextDelta("I don't know."), completed()])

    assert done_of(events).sources == ()


async def test_done_cost_is_a_decimal(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(session, [completed()])

    assert isinstance(done_of(events).cost_usd, Decimal)


# Model choice


async def test_chosen_model_is_sent_to_the_llm_and_reported_in_done(
    session: AsyncSession,
) -> None:
    await index_sample(session)

    events, llm = await run(session, [TextDelta("Yes."), completed()], model="claude-sonnet-5-5")

    assert llm.requests[0].model == "claude-sonnet-5-5"
    assert done_of(events).model == "claude-sonnet-5-5"


async def test_cost_uses_the_prices_of_the_chosen_model(session: AsyncSession) -> None:
    await index_sample(session)

    events, _ = await run(session, [completed(USAGE)], model="claude-sonnet-5-5")

    done = done_of(events)
    assert done.cost_usd == cost_usd("claude-sonnet-5-5", USAGE)
    assert done.cost_usd != cost_usd(DEFAULT_MODEL, USAGE)


# Failures


async def test_llm_error_mid_stream_propagates_after_the_events_before_it(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    best = (await retrieve(session))[0]
    llm = FakeLLMProvider(
        [TextDelta("She built"), cite(best), TextDelta(" a billing")],
        error=LLMError("connection dropped"),
    )
    received: list[AnswerEvent] = []

    with pytest.raises(LLMError, match="connection dropped"):
        async for event in answer(
            QUESTION, session=session, embedder=embedder(), llm=llm, owner_name=OWNER
        ):
            received.append(event)

    assert received == [
        started_for(await retrieve(session), llm),
        AnswerText("She built"),
        AnswerCitation(source_of(best), "cited"),
        AnswerText(" a billing"),
    ]


async def test_no_done_event_when_the_llm_fails(session: AsyncSession) -> None:
    await index_sample(session)
    llm = FakeLLMProvider([TextDelta("Partial")], error=LLMError("boom"))
    received: list[AnswerEvent] = []

    with pytest.raises(LLMError):
        async for event in answer(
            QUESTION, session=session, embedder=embedder(), llm=llm, owner_name=OWNER
        ):
            received.append(event)

    assert not any(isinstance(event, AnswerDone) for event in received)


@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
async def test_blank_question_is_rejected_without_calling_the_llm(
    session: AsyncSession, question: str
) -> None:
    await index_sample(session)
    llm = FakeLLMProvider()

    with pytest.raises(EmptyQueryError):
        await collect(
            answer(question, session=session, embedder=embedder(), llm=llm, owner_name=OWNER)
        )

    assert llm.requests == []


# Nothing indexed


async def test_with_nothing_indexed_the_request_has_no_documents(session: AsyncSession) -> None:
    _, llm = await run(session, [TextDelta("I don't know."), completed()])

    (request,) = llm.requests
    assert request.documents == ()


async def test_with_nothing_indexed_the_answer_still_streams(session: AsyncSession) -> None:
    events, _ = await run(session, [TextDelta("I don't know."), completed()])

    assert between(events) == [AnswerText("I don't know.")]
    assert done_of(events).sources == ()


async def test_with_nothing_indexed_any_citation_is_dropped(session: AsyncSession) -> None:
    events, _ = await run(session, [CitationDelta("chunk:1", "x"), completed()])

    assert between(events) == []
    assert isinstance(events[-1], AnswerDone)


# The new types


# A hook before the model call (guardrails: the daily budget)


class Blocked(Exception):
    """Stands in for a guardrail error (e.g. BudgetExceededError) raised by the hook."""


async def test_before_model_call_is_awaited_once_with_the_request_sent_to_the_model(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    llm = FakeLLMProvider([TextDelta("Yes."), completed()])
    seen: list[LLMRequest] = []

    async def before_model_call(request: LLMRequest) -> None:
        seen.append(request)

    await collect(
        answer(
            QUESTION,
            session=session,
            embedder=embedder(),
            llm=llm,
            owner_name=OWNER,
            before_model_call=before_model_call,
        )
    )

    assert len(seen) == 1
    assert seen == llm.requests


async def test_before_model_call_runs_before_the_model_is_called(session: AsyncSession) -> None:
    await index_sample(session)
    llm = FakeLLMProvider([TextDelta("Yes."), completed()])
    requests_sent_before_hook: list[int] = []

    async def before_model_call(request: LLMRequest) -> None:
        requests_sent_before_hook.append(len(llm.requests))

    await collect(
        answer(
            QUESTION,
            session=session,
            embedder=embedder(),
            llm=llm,
            owner_name=OWNER,
            before_model_call=before_model_call,
        )
    )

    assert requests_sent_before_hook == [0]
    assert len(llm.requests) == 1


async def test_before_model_call_runs_before_any_event_is_yielded(session: AsyncSession) -> None:
    await index_sample(session)
    llm = FakeLLMProvider([TextDelta("Yes."), completed()])
    received: list[AnswerEvent] = []
    events_before_hook: list[int] = []

    async def before_model_call(request: LLMRequest) -> None:
        events_before_hook.append(len(received))

    async for event in answer(
        QUESTION,
        session=session,
        embedder=embedder(),
        llm=llm,
        owner_name=OWNER,
        before_model_call=before_model_call,
    ):
        received.append(event)

    assert events_before_hook == [0]
    assert isinstance(received[0], AnswerStarted)


async def test_error_from_before_model_call_propagates_without_events_or_a_model_call(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    llm = FakeLLMProvider([TextDelta("Yes."), completed()])
    received: list[AnswerEvent] = []

    async def before_model_call(request: LLMRequest) -> None:
        raise Blocked

    with pytest.raises(Blocked):
        async for event in answer(
            QUESTION,
            session=session,
            embedder=embedder(),
            llm=llm,
            owner_name=OWNER,
            before_model_call=before_model_call,
        ):
            received.append(event)

    assert received == []
    assert llm.requests == []


async def test_any_exception_from_before_model_call_propagates_unchanged(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    llm = FakeLLMProvider()

    async def before_model_call(request: LLMRequest) -> None:
        raise RuntimeError("hook failed")

    with pytest.raises(RuntimeError, match="hook failed"):
        await collect(
            answer(
                QUESTION,
                session=session,
                embedder=embedder(),
                llm=llm,
                owner_name=OWNER,
                before_model_call=before_model_call,
            )
        )

    assert llm.requests == []


async def test_without_before_model_call_the_answer_is_unchanged(session: AsyncSession) -> None:
    await index_sample(session)
    results = await retrieve(session)
    llm = FakeLLMProvider([TextDelta("Yes."), completed()])

    events = await collect(
        answer(
            QUESTION,
            session=session,
            embedder=embedder(),
            llm=llm,
            owner_name=OWNER,
            before_model_call=None,
        )
    )

    assert events[0] == started_for(results, llm)
    assert events[1] == AnswerText("Yes.")
    assert isinstance(events[-1], AnswerDone)
    assert llm.requests == [build_request(QUESTION, results, model=DEFAULT_MODEL, owner_name=OWNER)]


def test_started_is_immutable() -> None:
    started = AnswerStarted(retrieved=(), max_cost_usd=Decimal("0.001"))

    with pytest.raises(AttributeError):
        started.retrieved = ()  # pyright: ignore[reportAttributeAccessIssue]


def test_source_is_immutable() -> None:
    source = Source(chunk_id=1, document_path="cv.md", heading_path=("CV",))

    with pytest.raises(AttributeError):
        source.chunk_id = 2  # pyright: ignore[reportAttributeAccessIssue]
