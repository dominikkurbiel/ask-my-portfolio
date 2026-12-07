"""Semantic search over stored chunks (cosine similarity in pgvector) on a real database."""

import math
import random
from collections.abc import Sequence

import pytest
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import REPO_ROOT
from app.modules import retrieval
from app.modules.embeddings import FakeEmbedder, Vector
from app.modules.ingestion import (
    CONTENT_SOURCE,
    EMBEDDING_DIMENSIONS,
    ChunkRecord,
    DocumentRecord,
    SourceFile,
    chunk_markdown,
    chunking_fingerprint,
    index_documents,
    load_markdown_files,
)
from app.modules.retrieval import DEFAULT_LIMIT, SearchResult, search_chunks

pytestmark = pytest.mark.integration

# The owner's content: the only source whose chunks may be pinned
SOURCE = CONTENT_SOURCE
MODEL = "stub-model"
QUERY = "what did she build?"


def axis(index: int) -> Vector:
    """A one-hot unit vector."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[index] = 1.0
    return vector


def at_similarity(similarity: float) -> Vector:
    """A unit vector whose cosine similarity to axis(0) is exactly `similarity`."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[0] = similarity
    vector[1] = math.sqrt(1.0 - similarity * similarity)
    return vector


class StubEmbedder:
    """Returns hand-made vectors for known texts and records every call.

    Queries map to axis(0) unless configured otherwise, so a stored vector's similarity to the
    query is controlled exactly by at_similarity().
    """

    def __init__(
        self,
        *,
        model_name: str = MODEL,
        queries: dict[str, Vector] | None = None,
        documents: dict[str, Vector] | None = None,
    ) -> None:
        self._model_name = model_name
        self._queries = queries if queries is not None else {QUERY: axis(0)}
        self._documents = documents or {}
        self.query_calls: list[str] = []
        self.document_calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return EMBEDDING_DIMENSIONS

    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.document_calls.append(list(texts))
        return [self._documents[text] for text in texts]

    async def embed_query(self, text: str) -> Vector:
        self.query_calls.append(text)
        return self._queries[text]


async def add_document(
    session: AsyncSession,
    *,
    path: str = "cv.md",
    source: str = SOURCE,
    chunks: Sequence[tuple[str, Vector]] = (),
    heading_path: Sequence[str] = ("CV",),
    embedding_model: str = MODEL,
) -> list[ChunkRecord]:
    """Store a document with chunks (content, embedding), positions in the given order."""
    records = [
        ChunkRecord(
            position=position,
            heading_path=list(heading_path),
            content=content,
            embedding=embedding,
            embedding_model=embedding_model,
            content_hash=f"{position:064d}",
        )
        for position, (content, embedding) in enumerate(chunks)
    ]
    session.add(
        DocumentRecord(
            source=source,
            path=path,
            content_hash="0" * 64,
            chunking=chunking_fingerprint(1500),
            chunks=records,
        )
    )
    await session.flush()
    return records


# Embedding the query


async def test_search_embeds_the_query_once_with_embed_query(session: AsyncSession) -> None:
    await add_document(session, chunks=[("Built a billing service.", at_similarity(0.9))])
    embedder = StubEmbedder()

    await search_chunks(session, embedder, QUERY)

    assert embedder.query_calls == [QUERY]
    assert embedder.document_calls == []


# Ordering and scores


async def test_results_are_ordered_by_score_highest_first(session: AsyncSession) -> None:
    await add_document(
        session,
        chunks=[
            ("middle", at_similarity(0.5)),
            ("best", at_similarity(0.9)),
            ("worst", at_similarity(0.1)),
        ],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert [result.content for result in results] == ["best", "middle", "worst"]


async def test_score_is_the_cosine_similarity_of_query_and_chunk(session: AsyncSession) -> None:
    await add_document(
        session,
        chunks=[
            ("same direction", axis(0)),
            ("close", at_similarity(0.8)),
            ("orthogonal", axis(1)),
            ("opposite", [-x for x in axis(0)]),
        ],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY)

    scores = {result.content: result.score for result in results}
    assert scores == {
        "same direction": pytest.approx(1.0, abs=1e-5),
        "close": pytest.approx(0.8, abs=1e-5),
        "orthogonal": pytest.approx(0.0, abs=1e-5),
        "opposite": pytest.approx(-1.0, abs=1e-5),
    }


async def test_score_does_not_depend_on_vector_length(session: AsyncSession) -> None:
    stretched = [3.0 * x for x in at_similarity(0.6)]
    await add_document(session, chunks=[("stretched", stretched)])
    embedder = StubEmbedder(queries={QUERY: [2.0 * x for x in axis(0)]})

    results = await search_chunks(session, embedder, QUERY)

    assert results[0].score == pytest.approx(0.6, abs=1e-5)


async def test_ties_in_score_are_ordered_by_chunk_id(session: AsyncSession) -> None:
    records = await add_document(
        session,
        chunks=[
            ("first", at_similarity(0.7)),
            ("second", at_similarity(0.7)),
            ("third", at_similarity(0.7)),
        ],
    )
    # Updating a row writes a new tuple at the end of the table, so a plain scan would now
    # return the first chunk last: the order must come from the query, not from storage.
    await session.execute(
        update(ChunkRecord).where(ChunkRecord.id == records[0].id).values(content="first")
    )

    results = await search_chunks(session, StubEmbedder(), QUERY)

    ids = [record.id for record in records]
    assert [result.chunk_id for result in results] == sorted(ids)


# Limit


async def test_default_limit_is_five() -> None:
    assert DEFAULT_LIMIT == 5


async def test_search_returns_at_most_default_limit_results(session: AsyncSession) -> None:
    await add_document(
        session,
        chunks=[(f"chunk {i}", at_similarity(i / 10)) for i in range(1, 8)],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert [result.content for result in results] == [
        "chunk 7",
        "chunk 6",
        "chunk 5",
        "chunk 4",
        "chunk 3",
    ]


async def test_search_returns_at_most_the_given_limit(session: AsyncSession) -> None:
    await add_document(
        session,
        chunks=[(f"chunk {i}", at_similarity(i / 10)) for i in range(1, 8)],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=2)

    assert [result.content for result in results] == ["chunk 7", "chunk 6"]


async def test_limit_above_the_number_of_chunks_returns_all_of_them(
    session: AsyncSession,
) -> None:
    await add_document(session, chunks=[("a", at_similarity(0.9)), ("b", at_similarity(0.2))])

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=50)

    assert [result.content for result in results] == ["a", "b"]


@pytest.mark.parametrize("limit", [0, -1])
async def test_limit_below_one_is_rejected(session: AsyncSession, limit: int) -> None:
    with pytest.raises(ValueError):
        await search_chunks(session, StubEmbedder(), QUERY, limit=limit)


# Minimum score


async def test_results_below_min_score_are_left_out(session: AsyncSession) -> None:
    await add_document(
        session,
        chunks=[
            ("high", at_similarity(0.9)),
            ("medium", at_similarity(0.6)),
            ("low", at_similarity(0.3)),
        ],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY, min_score=0.5)

    assert [result.content for result in results] == ["high", "medium"]


async def test_result_with_score_equal_to_min_score_is_kept(session: AsyncSession) -> None:
    # One-hot vectors are exact in float32, so the score is exactly 1.0
    await add_document(session, chunks=[("exact", axis(0))])

    results = await search_chunks(session, StubEmbedder(), QUERY, min_score=1.0)

    assert [result.content for result in results] == ["exact"]


async def test_min_score_above_every_result_returns_nothing(session: AsyncSession) -> None:
    await add_document(session, chunks=[("a", at_similarity(0.4)), ("b", at_similarity(0.2))])

    results = await search_chunks(session, StubEmbedder(), QUERY, min_score=0.5)

    assert results == []


async def test_without_min_score_even_unrelated_chunks_are_returned(
    session: AsyncSession,
) -> None:
    await add_document(
        session,
        chunks=[("orthogonal", axis(1)), ("opposite", [-x for x in axis(0)])],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY, min_score=None)

    assert [result.content for result in results] == ["orthogonal", "opposite"]


async def test_min_score_and_limit_apply_together(session: AsyncSession) -> None:
    await add_document(
        session,
        chunks=[(f"chunk {i}", at_similarity(i / 10)) for i in range(1, 10)],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=3, min_score=0.85)

    assert [result.content for result in results] == ["chunk 9"]


# What a result carries


async def test_result_carries_chunk_and_document_details(session: AsyncSession) -> None:
    (record,) = await add_document(
        session,
        source="content",
        path="o-mnie/życiorys.md",
        heading_path=("Życiorys", "Doświadczenie", "Usługa płatności"),
        chunks=[("Zbudowała usługę płatności w Łodzi.", at_similarity(0.9))],
    )

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert results == [
        SearchResult(
            chunk_id=record.id,
            source="content",
            document_path="o-mnie/życiorys.md",
            heading_path=("Życiorys", "Doświadczenie", "Usługa płatności"),
            content="Zbudowała usługę płatności w Łodzi.",
            score=pytest.approx(0.9, abs=1e-5),  # pyright: ignore[reportArgumentType]
        )
    ]


async def test_heading_path_is_a_tuple(session: AsyncSession) -> None:
    await add_document(session, heading_path=("CV", "Skills"), chunks=[("x", axis(0))])

    (result,) = await search_chunks(session, StubEmbedder(), QUERY)

    assert isinstance(result.heading_path, tuple)
    assert result.heading_path == ("CV", "Skills")


async def test_chunks_without_headings_have_an_empty_heading_path(
    session: AsyncSession,
) -> None:
    await add_document(session, heading_path=(), chunks=[("intro", axis(0))])

    (result,) = await search_chunks(session, StubEmbedder(), QUERY)

    assert result.heading_path == ()


async def test_results_from_several_documents_point_to_their_own_document(
    session: AsyncSession,
) -> None:
    await add_document(session, path="cv.md", chunks=[("from cv", at_similarity(0.9))])
    await add_document(session, path="about.md", chunks=[("from about", at_similarity(0.8))])

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert [(r.document_path, r.content) for r in results] == [
        ("cv.md", "from cv"),
        ("about.md", "from about"),
    ]


async def test_search_result_is_immutable() -> None:
    result = SearchResult(
        chunk_id=1,
        source="content",
        document_path="cv.md",
        heading_path=("CV",),
        content="x",
        score=0.5,
    )

    with pytest.raises(AttributeError):
        result.score = 1.0  # pyright: ignore[reportAttributeAccessIssue]


# Embedding model


async def test_chunks_embedded_by_another_model_are_never_returned(
    session: AsyncSession,
) -> None:
    await add_document(
        session,
        path="old.md",
        embedding_model="another-model",
        chunks=[("old model, identical vector", axis(0))],
    )
    await add_document(session, path="cv.md", chunks=[("current model", at_similarity(0.3))])

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert [result.content for result in results] == ["current model"]


def around_query(similarity: float, seed: int) -> Vector:
    """A random-looking vector at the given cosine similarity with the query (axis 0).

    Realistic, varied vectors matter here: HNSW builds a well-connected graph from them,
    unlike a handful of hand-made axis vectors.
    """
    rng = random.Random(seed)  # noqa: S311 (test data, not security)
    rest = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIMENSIONS - 1)]
    norm = math.sqrt(sum(x * x for x in rest))
    scale = math.sqrt(1 - similarity**2) / norm
    return [similarity, *(x * scale for x in rest)]


async def test_model_filter_still_fills_the_limit_when_hnsw_is_used(session: AsyncSession) -> None:
    # 120 chunks of another model sit right next to the query; ours are further away. An HNSW
    # scan looks at ~40 nearest candidates and filters afterwards, so without iterative scans
    # every candidate would be filtered out and nothing would come back.
    await add_document(
        session,
        path="old.md",
        embedding_model="another-model",
        chunks=[(f"old {i}", around_query(0.9, seed=i)) for i in range(120)],
    )
    await add_document(
        session,
        path="cv.md",
        chunks=[(f"current {i}", around_query(0.5, seed=1000 + i)) for i in range(5)],
    )
    # Make the planner use the HNSW index even on this small table
    await session.execute(text("SET LOCAL enable_seqscan = off"))
    await session.execute(text("SET LOCAL enable_sort = off"))

    results = await search_chunks(session, StubEmbedder(), QUERY)

    # HNSW is approximate, so how many of the 5 are found depends on the graph (other tests'
    # rows live in the same index). The bug this guards against returns none at all.
    assert results
    assert all(result.content.startswith("current") for result in results)


async def test_only_another_models_chunks_stored_returns_nothing(session: AsyncSession) -> None:
    await add_document(session, embedding_model="another-model", chunks=[("x", axis(0))])

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert results == []


# Empty database and invalid queries


async def test_searching_an_empty_database_returns_nothing(session: AsyncSession) -> None:
    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert results == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
async def test_blank_query_is_rejected_before_embedding(session: AsyncSession, query: str) -> None:
    embedder = StubEmbedder()

    with pytest.raises(ValueError):
        await search_chunks(session, embedder, query)

    assert embedder.query_calls == []
    assert embedder.document_calls == []


async def test_polish_query_is_embedded_unchanged(session: AsyncSession) -> None:
    query = "Gdzie pracowała? Źródła, łódź, żółć"
    await add_document(session, chunks=[("x", axis(0))])
    embedder = StubEmbedder(queries={query: axis(0)})

    results = await search_chunks(session, embedder, query)

    assert embedder.query_calls == [query]
    assert [result.content for result in results] == ["x"]


# Searching what indexing stored


async def test_search_finds_chunks_stored_by_index_documents(session: AsyncSession) -> None:
    markdown = "# CV\n\n## Billing\n\nInvoices and retries.\n\n## Hobbies\n\nClimbing.\n"
    billing, hobbies = chunk_markdown(markdown)
    embedder = StubEmbedder(
        documents={billing.text: at_similarity(0.9), hobbies.text: at_similarity(0.2)}
    )
    await index_documents(
        session, embedder, source=SOURCE, files=[SourceFile(path="cv.md", text=markdown)]
    )

    results = await search_chunks(session, embedder, QUERY)

    assert [(r.document_path, r.heading_path, r.content) for r in results] == [
        ("cv.md", ("CV", "Billing"), "Invoices and retries."),
        ("cv.md", ("CV", "Hobbies"), "Climbing."),
    ]
    assert results[0].score == pytest.approx(0.9, abs=1e-5)


async def test_sample_content_question_about_payments_finds_the_billing_service(
    session: AsyncSession,
) -> None:
    embedder = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)
    files = load_markdown_files(REPO_ROOT / "content.example")
    await index_documents(session, embedder, source="content", files=files)

    results = await search_chunks(session, embedder, "invoices retries failed payments")

    assert results[0].document_path == "cv.md"
    assert results[0].heading_path[-1] == "Billing service"
    assert "retries failed payments" in results[0].content


# Pinned chunks (sections marked <!-- pin -->): always included on request


async def pin(session: AsyncSession, *records: ChunkRecord) -> None:
    """Mark stored chunks as pinned, as indexing does for sections with a pin marker."""
    await session.execute(
        update(ChunkRecord)
        .where(ChunkRecord.id.in_([record.id for record in records]))
        .values(pinned=True)
    )


def summary(results: Sequence[SearchResult]) -> list[tuple[str, bool]]:
    return [(result.content, result.pinned) for result in results]


async def test_search_result_is_not_pinned_by_default() -> None:
    result = SearchResult(
        chunk_id=1,
        source="content",
        document_path="cv.md",
        heading_path=("CV",),
        content="x",
        score=0.5,
    )

    assert result.pinned is False


async def test_at_most_three_pinned_chunks_are_included() -> None:
    assert retrieval.MAX_PINNED_CHUNKS == 3


async def test_default_search_ranks_pinned_chunks_like_any_other_chunk(
    session: AsyncSession,
) -> None:
    profile, *_ = await add_document(
        session,
        chunks=[
            ("profile", at_similarity(0.1)),
            ("best", at_similarity(0.9)),
            ("middle", at_similarity(0.5)),
        ],
    )
    await pin(session, profile)

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=2)

    assert summary(results) == [("best", False), ("middle", False)]


async def test_default_search_reports_every_result_as_not_pinned(session: AsyncSession) -> None:
    profile, *_ = await add_document(
        session, chunks=[("profile", at_similarity(0.9)), ("other", at_similarity(0.5))]
    )
    await pin(session, profile)

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert summary(results) == [("profile", False), ("other", False)]


async def test_include_pinned_puts_pinned_chunks_before_the_search_results(
    session: AsyncSession,
) -> None:
    profile, *_ = await add_document(
        session,
        chunks=[
            ("profile", at_similarity(0.1)),
            ("best", at_similarity(0.9)),
            ("middle", at_similarity(0.5)),
        ],
    )
    await pin(session, profile)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert summary(results) == [("profile", True), ("best", False), ("middle", False)]


async def test_pinned_chunks_do_not_use_up_the_limit(session: AsyncSession) -> None:
    profile, *_ = await add_document(
        session,
        chunks=[
            ("profile", at_similarity(0.1)),
            ("best", at_similarity(0.9)),
            ("middle", at_similarity(0.5)),
            ("worst", at_similarity(0.3)),
        ],
    )
    await pin(session, profile)

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=2, include_pinned=True)

    assert summary(results) == [("profile", True), ("best", False), ("middle", False)]


async def test_pinned_chunk_among_the_best_matches_appears_once_as_pinned(
    session: AsyncSession,
) -> None:
    _, profile, *_ = await add_document(
        session,
        chunks=[
            ("middle", at_similarity(0.5)),
            ("profile", at_similarity(0.95)),
            ("best", at_similarity(0.9)),
            ("worst", at_similarity(0.3)),
        ],
    )
    await pin(session, profile)

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=2, include_pinned=True)

    assert summary(results) == [("profile", True), ("best", False), ("middle", False)]


async def test_pinned_chunk_carries_its_real_score(session: AsyncSession) -> None:
    profile, *_ = await add_document(
        session, chunks=[("profile", at_similarity(0.2)), ("best", at_similarity(0.9))]
    )
    await pin(session, profile)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert results[0].content == "profile"
    assert results[0].score == pytest.approx(0.2, abs=1e-5)


async def test_pinned_result_carries_chunk_and_document_details(session: AsyncSession) -> None:
    (record,) = await add_document(
        session,
        source="content",
        path="życiorys.md",
        heading_path=("Życiorys", "Podsumowanie"),
        chunks=[("Inżynier z Łodzi, 8 lat doświadczenia.", at_similarity(0.4))],
    )
    await pin(session, record)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert results == [
        SearchResult(
            chunk_id=record.id,
            source="content",
            document_path="życiorys.md",
            heading_path=("Życiorys", "Podsumowanie"),
            content="Inżynier z Łodzi, 8 lat doświadczenia.",
            score=pytest.approx(0.4, abs=1e-5),  # pyright: ignore[reportArgumentType]
            pinned=True,
        )
    ]


async def test_pinned_chunks_come_in_document_order_not_by_score(session: AsyncSession) -> None:
    # b.md is stored first (lower ids), but a.md comes first in document order
    b_first, b_second = await add_document(
        session,
        path="b.md",
        chunks=[("b0", at_similarity(0.9)), ("b1", at_similarity(0.95))],
    )
    (a_only,) = await add_document(session, path="a.md", chunks=[("a0", at_similarity(0.1))])
    await pin(session, b_second, b_first, a_only)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert summary(results) == [("a0", True), ("b0", True), ("b1", True)]


async def test_pinned_chunks_within_a_document_follow_their_position(
    session: AsyncSession,
) -> None:
    records = await add_document(
        session,
        chunks=[
            ("first", at_similarity(0.1)),
            ("second", at_similarity(0.9)),
            ("third", at_similarity(0.5)),
        ],
    )
    # An update moves the first row to the end of the table: order must come from positions
    await session.execute(
        update(ChunkRecord).where(ChunkRecord.id == records[0].id).values(content="first")
    )
    await pin(session, *records)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert summary(results) == [("first", True), ("second", True), ("third", True)]


async def test_only_the_first_max_pinned_chunks_in_document_order_are_included(
    session: AsyncSession,
) -> None:
    pinned = await add_document(
        session,
        path="a.md",
        chunks=[(f"pinned {i}", at_similarity(0.1 + i / 100)) for i in range(5)],
    )
    await add_document(session, path="b.md", chunks=[("best", at_similarity(0.9))])
    await pin(session, *pinned)

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=1, include_pinned=True)

    assert summary(results) == [
        ("pinned 0", True),
        ("pinned 1", True),
        ("pinned 2", True),
        ("best", False),
    ]
    assert len([result for result in results if result.pinned]) == retrieval.MAX_PINNED_CHUNKS


async def test_pinned_chunks_of_another_embedding_model_are_ignored(
    session: AsyncSession,
) -> None:
    (old,) = await add_document(
        session,
        path="old.md",
        embedding_model="another-model",
        chunks=[("old profile", at_similarity(0.9))],
    )
    await add_document(session, path="cv.md", chunks=[("current", at_similarity(0.3))])
    await pin(session, old)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert summary(results) == [("current", False)]


async def test_pinned_chunks_of_another_source_are_ignored(session: AsyncSession) -> None:
    # Text from a repository can be written by other people: a marker planted in a README
    # must not put that text in front of the model on every question
    (planted,) = await add_document(
        session,
        source="github:someone/repo",
        path="README.md",
        chunks=[("planted", at_similarity(0.1))],
    )
    await add_document(session, path="cv.md", chunks=[("current", at_similarity(0.3))])
    await pin(session, planted)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert ("planted", True) not in summary(results)
    assert all(not result.pinned for result in results)


async def test_pinned_chunks_of_another_source_do_not_take_the_owners_slots(
    session: AsyncSession,
) -> None:
    # "A.md" sorts before "cv.md": by path alone the planted pins would come first
    planted = await add_document(
        session,
        source="github:someone/repo",
        path="A.md",
        chunks=[(f"planted {i}", at_similarity(0.1)) for i in range(3)],
    )
    (profile,) = await add_document(session, path="cv.md", chunks=[("profile", at_similarity(0.2))])
    await pin(session, *planted, profile)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert [result.content for result in results if result.pinned] == ["profile"]


async def test_pinned_chunks_of_another_model_do_not_use_up_the_pinned_maximum(
    session: AsyncSession,
) -> None:
    old = await add_document(
        session,
        path="a-old.md",
        embedding_model="another-model",
        chunks=[(f"old {i}", at_similarity(0.5)) for i in range(3)],
    )
    (current,) = await add_document(
        session, path="b-current.md", chunks=[("current profile", at_similarity(0.2))]
    )
    await pin(session, *old, current)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert summary(results) == [("current profile", True)]


async def test_min_score_does_not_filter_out_pinned_chunks(session: AsyncSession) -> None:
    profile, *_ = await add_document(
        session,
        chunks=[
            ("profile", at_similarity(0.1)),
            ("high", at_similarity(0.9)),
            ("low", at_similarity(0.3)),
        ],
    )
    await pin(session, profile)

    results = await search_chunks(
        session, StubEmbedder(), QUERY, min_score=0.5, include_pinned=True
    )

    assert summary(results) == [("profile", True), ("high", False)]


async def test_include_pinned_without_pinned_chunks_is_the_usual_search(
    session: AsyncSession,
) -> None:
    await add_document(
        session,
        chunks=[(f"chunk {i}", at_similarity(i / 10)) for i in range(1, 8)],
    )
    usual = await search_chunks(session, StubEmbedder(), QUERY, limit=3)

    results = await search_chunks(session, StubEmbedder(), QUERY, limit=3, include_pinned=True)

    assert results == usual


async def test_only_pinned_chunks_stored_returns_just_the_pinned_ones(
    session: AsyncSession,
) -> None:
    records = await add_document(
        session, chunks=[("one", at_similarity(0.4)), ("two", at_similarity(0.6))]
    )
    await pin(session, *records)

    results = await search_chunks(session, StubEmbedder(), QUERY, include_pinned=True)

    assert summary(results) == [("one", True), ("two", True)]


async def test_include_pinned_still_rejects_a_blank_query(session: AsyncSession) -> None:
    embedder = StubEmbedder()

    with pytest.raises(ValueError):
        await search_chunks(session, embedder, "   ", include_pinned=True)

    assert embedder.query_calls == []


async def test_include_pinned_embeds_the_query_only_once(session: AsyncSession) -> None:
    profile, *_ = await add_document(
        session, chunks=[("profile", at_similarity(0.1)), ("best", at_similarity(0.9))]
    )
    await pin(session, profile)
    embedder = StubEmbedder()

    await search_chunks(session, embedder, QUERY, include_pinned=True)

    assert embedder.query_calls == [QUERY]


async def test_sample_content_profile_is_included_for_an_unrelated_question(
    session: AsyncSession,
) -> None:
    embedder = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)
    files = load_markdown_files(REPO_ROOT / "content.example")
    await index_documents(session, embedder, source="content", files=files)

    results = await search_chunks(
        session, embedder, "invoices retries failed payments", limit=1, include_pinned=True
    )

    assert [(r.heading_path[-1], r.pinned) for r in results] == [
        ("Profile", True),
        ("Billing service", False),
    ]


# The question's language: a Polish question searches the Polish translation of a file


async def test_polish_search_uses_the_polish_version_of_a_translated_file(
    session: AsyncSession,
) -> None:
    await add_document(session, path="cv.md", chunks=[("english cv", at_similarity(0.9))])
    await add_document(session, path="cv.pl.md", chunks=[("polskie cv", at_similarity(0.5))])
    await add_document(session, path="about.md", chunks=[("about", at_similarity(0.3))])

    results = await search_chunks(session, StubEmbedder(), QUERY, language="pl")

    assert [result.content for result in results] == ["polskie cv", "about"]


async def test_english_search_skips_the_polish_version(session: AsyncSession) -> None:
    await add_document(session, path="cv.md", chunks=[("english cv", at_similarity(0.5))])
    await add_document(session, path="cv.pl.md", chunks=[("polskie cv", at_similarity(0.9))])

    results = await search_chunks(session, StubEmbedder(), QUERY, language="en")

    assert [result.content for result in results] == ["english cv"]


async def test_search_without_a_language_uses_every_file(session: AsyncSession) -> None:
    await add_document(session, path="cv.md", chunks=[("english cv", at_similarity(0.9))])
    await add_document(session, path="cv.pl.md", chunks=[("polskie cv", at_similarity(0.5))])

    results = await search_chunks(session, StubEmbedder(), QUERY)

    assert [result.content for result in results] == ["english cv", "polskie cv"]


async def test_polish_search_pins_only_the_polish_profile(session: AsyncSession) -> None:
    english, *_ = await add_document(
        session, path="cv.md", chunks=[("english profile", at_similarity(0.1))]
    )
    polish, *_ = await add_document(
        session, path="cv.pl.md", chunks=[("polski profil", at_similarity(0.1))]
    )
    await pin(session, english, polish)

    results = await search_chunks(
        session, StubEmbedder(), QUERY, include_pinned=True, language="pl"
    )

    assert summary(results) == [("polski profil", True)]
