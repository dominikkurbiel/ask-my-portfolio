"""Semantic search: the chunks whose embeddings are closest to the question's."""

import math
from dataclasses import dataclass, replace
from typing import Any

from sqlalchemy import Row, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.embeddings import Embedder
from app.modules.ingestion import CONTENT_SOURCE, ChunkRecord, DocumentRecord
from app.modules.language import Language
from app.modules.retrieval.translations import skipped_translations

# Measured with the retrieval eval: the top 5 covers every answerable question of the set,
# while the top 3 misses two of eight. Claude filters out the irrelevant extra chunks.
DEFAULT_LIMIT = 5

# Pinned chunks (<!-- pin --> in the content) are added on top of the search results. The cap
# keeps a content mistake (pinning a whole document) from inflating every prompt and its cost.
MAX_PINNED_CHUNKS = 3


class EmptyQueryError(ValueError):
    """The question is empty or only whitespace."""


@dataclass(frozen=True)
class SearchResult:
    chunk_id: int
    source: str
    document_path: str
    heading_path: tuple[str, ...]
    content: str
    # Cosine similarity with the question: 1 = same direction, 0 = unrelated, -1 = opposite
    score: float
    # Included because it is pinned, not because it was among the most similar
    pinned: bool = False


async def search_chunks(
    session: AsyncSession,
    embedder: Embedder,
    query: str,
    *,
    limit: int = DEFAULT_LIMIT,
    min_score: float | None = None,
    include_pinned: bool = False,
    language: Language | None = None,
) -> list[SearchResult]:
    """The `limit` chunks most similar to `query`, best first.

    With `include_pinned`, the pinned chunks (at most MAX_PINNED_CHUNKS, in document order)
    come first, whatever their score, followed by the `limit` best of the others.

    With `language`, a file that has a translation in that language is left out, so that
    the search reads e.g. cv.pl.md for a Polish question (see translations.py).

    The HNSW index is approximate, so which of several equally scored chunks make the cut at
    the limit isn't guaranteed; within the returned set, equal scores are ordered by chunk id.
    """
    if not query.strip():
        raise EmptyQueryError("The search query is empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_vector = await embedder.embed_query(query)
    skipped_ids = await _skipped_document_ids(session, language)
    # pgvector's <=> operator: cosine distance = 1 - cosine similarity
    distance = ChunkRecord.embedding.cosine_distance(query_vector).label("distance")

    # An HNSW scan returns its nearest candidates first and only then applies the WHERE filter
    # below. If most candidates belong to another embedding model (e.g. while re-indexing with a
    # new model), fewer than `limit` rows would come back. Iterative scans keep searching until
    # enough rows pass the filter (pgvector >= 0.8); relaxed order is fine, we re-sort below.
    await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))

    pinned: list[SearchResult] = []
    if include_pinned:
        pinned_rows = await session.execute(
            select(
                ChunkRecord.id,
                ChunkRecord.heading_path,
                ChunkRecord.content,
                DocumentRecord.source,
                DocumentRecord.path,
                distance,
            )
            .join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)
            .where(
                ChunkRecord.pinned,
                ChunkRecord.embedding_model == embedder.model_name,
                # Only the owner's own content: a planted marker in a repository's README
                # must not put that text in front of the model on every question
                DocumentRecord.source == CONTENT_SOURCE,
                DocumentRecord.id.not_in(skipped_ids),
            )
            .order_by(DocumentRecord.path, ChunkRecord.position)
            .limit(MAX_PINNED_CHUNKS)
        )
        # min_score doesn't apply: a pinned chunk is sent whatever its similarity. A zero vector
        # has no direction (NaN score): report 0, a pinned chunk is still sent.
        pinned = [_result(row, pinned=True) for row in pinned_rows]
        pinned = [
            result if not math.isnan(result.score) else replace(result, score=0.0)
            for result in pinned
        ]
    pinned_ids = [result.chunk_id for result in pinned]

    nearest = (
        select(
            ChunkRecord.id,
            ChunkRecord.heading_path,
            ChunkRecord.content,
            DocumentRecord.source,
            DocumentRecord.path,
            distance,
        )
        .join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)
        # Vectors from different models live in different spaces: never compare them
        .where(ChunkRecord.embedding_model == embedder.model_name)
        # Already included as pinned: the search fills `limit` with other chunks
        .where(ChunkRecord.id.not_in(pinned_ids))
        .where(DocumentRecord.id.not_in(skipped_ids))
        # Plain ORDER BY distance + LIMIT is the shape a vector index (HNSW) can serve
        .order_by(distance)
        .limit(limit)
        .subquery()
    )
    # Re-sort the found rows: exact order (the scan may be relaxed) and stable ties by id
    rows = await session.execute(select(nearest).order_by(nearest.c.distance, nearest.c.id))

    results: list[SearchResult] = []
    for row in rows:
        result = _result(row, pinned=False)
        if math.isnan(result.score):  # a zero vector has no direction, so no similarity
            continue
        if min_score is not None and result.score < min_score:
            continue
        results.append(result)
    return pinned + results


async def _skipped_document_ids(session: AsyncSession, language: Language | None) -> list[int]:
    """Ids of the documents to leave out for `language`: the other version of a translated file."""
    if language is None:
        return []
    rows = (
        await session.execute(select(DocumentRecord.id, DocumentRecord.source, DocumentRecord.path))
    ).all()
    skipped = skipped_translations(((row.source, row.path) for row in rows), language)
    return [row.id for row in rows if (row.source, row.path) in skipped]


# (id, heading_path, content, source, path, distance): the columns both queries select
type _ChunkRow = Row[int, list[str], str, str, str, Any]


def _result(row: _ChunkRow, *, pinned: bool) -> SearchResult:
    return SearchResult(
        chunk_id=row.id,
        source=row.source,
        document_path=row.path,
        heading_path=tuple(row.heading_path),
        content=row.content,
        # pgvector's <=> operator: cosine distance = 1 - cosine similarity
        score=1 - float(row.distance),
        pinned=pinned,
    )
