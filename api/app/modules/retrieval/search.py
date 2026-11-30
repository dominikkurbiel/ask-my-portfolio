"""Semantic search: the chunks whose embeddings are closest to the question's."""

import math
from dataclasses import dataclass

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.embeddings import Embedder
from app.modules.ingestion import ChunkRecord, DocumentRecord

# Measured with the retrieval eval: the top 5 covers every answerable question of the set,
# while the top 3 misses two of eight. Claude filters out the irrelevant extra chunks.
DEFAULT_LIMIT = 5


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


async def search_chunks(
    session: AsyncSession,
    embedder: Embedder,
    query: str,
    *,
    limit: int = DEFAULT_LIMIT,
    min_score: float | None = None,
) -> list[SearchResult]:
    """The `limit` chunks most similar to `query`, best first.

    The HNSW index is approximate, so which of several equally scored chunks make the cut at
    the limit isn't guaranteed; within the returned set, equal scores are ordered by chunk id.
    """
    if not query.strip():
        raise EmptyQueryError("The search query is empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_vector = await embedder.embed_query(query)
    # pgvector's <=> operator: cosine distance = 1 - cosine similarity
    distance = ChunkRecord.embedding.cosine_distance(query_vector).label("distance")

    # An HNSW scan returns its nearest candidates first and only then applies the WHERE filter
    # below. If most candidates belong to another embedding model (e.g. while re-indexing with a
    # new model), fewer than `limit` rows would come back. Iterative scans keep searching until
    # enough rows pass the filter (pgvector >= 0.8); relaxed order is fine, we re-sort below.
    await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))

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
        # Plain ORDER BY distance + LIMIT is the shape a vector index (HNSW) can serve
        .order_by(distance)
        .limit(limit)
        .subquery()
    )
    # Re-sort the found rows: exact order (the scan may be relaxed) and stable ties by id
    rows = await session.execute(select(nearest).order_by(nearest.c.distance, nearest.c.id))

    results: list[SearchResult] = []
    for row in rows:
        score = 1 - float(row.distance)
        if math.isnan(score):  # a zero vector has no direction, so no similarity
            continue
        if min_score is not None and score < min_score:
            continue
        results.append(
            SearchResult(
                chunk_id=row.id,
                source=row.source,
                document_path=row.path,
                heading_path=tuple(row.heading_path),
                content=row.content,
                score=score,
            )
        )
    return results
