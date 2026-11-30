"""Semantic search: the chunks whose embeddings are closest to the question's."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.embeddings import Embedder
from app.modules.ingestion import ChunkRecord, DocumentRecord

# Measured with the retrieval eval: the top 5 covers every answerable question of the set,
# while the top 3 misses two of eight. Claude filters out the irrelevant extra chunks.
DEFAULT_LIMIT = 5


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
    """The `limit` chunks most similar to `query`, best first."""
    if not query.strip():
        raise ValueError("The search query is empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    query_vector = await embedder.embed_query(query)
    # pgvector's <=> operator: cosine distance = 1 - cosine similarity
    distance = ChunkRecord.embedding.cosine_distance(query_vector).label("distance")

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
    # Re-sort the few found rows so equal scores always come back in the same order
    rows = await session.execute(select(nearest).order_by(nearest.c.distance, nearest.c.id))

    results = [
        SearchResult(
            chunk_id=row.id,
            source=row.source,
            document_path=row.path,
            heading_path=tuple(row.heading_path),
            content=row.content,
            score=1 - float(row.distance),
        )
        for row in rows
    ]
    if min_score is not None:
        results = [result for result in results if result.score >= min_score]
    return results
