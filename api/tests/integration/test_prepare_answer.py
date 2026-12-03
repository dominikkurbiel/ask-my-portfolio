"""prepare_answer: retrieval + request building (needs the database, never the model).

Together with stream_answer it must behave exactly like answer().
"""

from collections.abc import AsyncIterator, Sequence

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.answering import (
    DEFAULT_MAX_TOKENS,
    AnswerEvent,
    PreparedAnswer,
    answer,
    build_request,
    prepare_answer,
    stream_answer,
)
from app.modules.embeddings import FakeEmbedder
from app.modules.ingestion import EMBEDDING_DIMENSIONS, SourceFile, index_documents
from app.modules.llm import (
    DEFAULT_MODEL,
    CitationDelta,
    Completed,
    FakeLLMProvider,
    LLMEvent,
    TextDelta,
    Usage,
)
from app.modules.retrieval import DEFAULT_LIMIT, EmptyQueryError, SearchResult, search_chunks

pytestmark = pytest.mark.integration

OWNER = "Jane Doe"
QUESTION = "Did she build a billing service for payments?"
SONNET = "claude-sonnet-5-5"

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
    return await search_chunks(session, embedder(), question, limit=limit)


async def collect(events: AsyncIterator[AnswerEvent]) -> list[AnswerEvent]:
    return [event async for event in events]


# prepare_answer


async def test_prepare_answer_builds_the_request_answer_would_send(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session, limit=2)

    prepared = await prepare_answer(
        QUESTION,
        session=session,
        embedder=embedder(),
        owner_name=OWNER,
        owner_rules="Never discuss salary.",
        model=SONNET,
        limit=2,
        max_tokens=300,
    )

    assert prepared.request == build_request(
        QUESTION,
        results,
        model=SONNET,
        owner_name=OWNER,
        owner_rules="Never discuss salary.",
        max_tokens=300,
    )


async def test_prepare_answer_keeps_the_retrieved_results_in_order(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session)

    prepared = await prepare_answer(
        QUESTION, session=session, embedder=embedder(), owner_name=OWNER
    )

    assert prepared.results == tuple(results)


async def test_prepare_answer_uses_default_model_limit_and_max_tokens(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    results = await retrieve(session, limit=DEFAULT_LIMIT)

    prepared = await prepare_answer(
        QUESTION, session=session, embedder=embedder(), owner_name=OWNER
    )

    assert prepared.request == build_request(
        QUESTION, results, model=DEFAULT_MODEL, owner_name=OWNER, max_tokens=DEFAULT_MAX_TOKENS
    )


async def test_prepare_answer_documents_match_the_results(session: AsyncSession) -> None:
    await index_sample(session)

    prepared = await prepare_answer(
        QUESTION, session=session, embedder=embedder(), owner_name=OWNER
    )

    assert [document.source for document in prepared.request.documents] == [
        f"chunk:{result.chunk_id}" for result in prepared.results
    ]


async def test_prepare_answer_passes_a_polish_question_unchanged(session: AsyncSession) -> None:
    await index_sample(session)
    question = "Czy lubi gęste, dobrze przetestowane systemy?"

    prepared = await prepare_answer(
        question, session=session, embedder=embedder(), owner_name=OWNER
    )

    assert prepared.request.question == question


async def test_prepare_answer_with_nothing_indexed_has_no_documents(
    session: AsyncSession,
) -> None:
    prepared = await prepare_answer(
        QUESTION, session=session, embedder=embedder(), owner_name=OWNER
    )

    assert prepared.results == ()
    assert prepared.request.documents == ()


@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
async def test_prepare_answer_rejects_a_blank_question(
    session: AsyncSession, question: str
) -> None:
    with pytest.raises(EmptyQueryError):
        await prepare_answer(question, session=session, embedder=embedder(), owner_name=OWNER)


async def test_prepare_answer_returns_a_prepared_answer(session: AsyncSession) -> None:
    prepared = await prepare_answer(
        QUESTION, session=session, embedder=embedder(), owner_name=OWNER
    )

    assert isinstance(prepared, PreparedAnswer)


# prepare_answer + stream_answer == answer


async def test_prepared_and_streamed_answer_yields_the_same_events_as_answer(
    session: AsyncSession,
) -> None:
    await index_sample(session)
    best = (await retrieve(session))[0]
    llm_events: Sequence[LLMEvent] = [
        TextDelta("She built "),
        CitationDelta(source=f"chunk:{best.chunk_id}", cited_text="billing service"),
        CitationDelta(source="chunk:999999", cited_text="not sent"),
        TextDelta("a billing service."),
        Completed(usage=Usage(input_tokens=1200, output_tokens=80), stop_reason="end_turn"),
    ]
    via_answer = FakeLLMProvider(llm_events)
    via_parts = FakeLLMProvider(llm_events)

    expected = await collect(
        answer(QUESTION, session=session, embedder=embedder(), llm=via_answer, owner_name=OWNER)
    )
    prepared = await prepare_answer(
        QUESTION, session=session, embedder=embedder(), owner_name=OWNER
    )
    events = await collect(stream_answer(prepared, via_parts))

    assert events == expected
    assert via_parts.requests == via_answer.requests
