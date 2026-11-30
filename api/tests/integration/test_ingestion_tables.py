"""The documents and chunks tables on a real PostgreSQL + pgvector."""

from collections.abc import AsyncIterator

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import create_engine
from app.modules.ingestion import EMBEDDING_DIMENSIONS, ChunkRecord, DocumentRecord

pytestmark = pytest.mark.integration


@pytest.fixture
async def session(database_url: str) -> AsyncIterator[AsyncSession]:
    engine = create_engine(database_url)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
        await session.rollback()
    await engine.dispose()


def one_hot(index: int) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[index] = 1.0
    return vector


def chunk(position: int, embedding: list[float]) -> ChunkRecord:
    return ChunkRecord(
        position=position,
        heading_path=["Jane Doe", f"Section {position}"],
        content=f"Content {position}",
        embedding=embedding,
        embedding_model="test-model",
        content_hash=f"hash-{position}",
    )


async def test_chunks_are_stored_and_ordered_by_cosine_distance(session: AsyncSession) -> None:
    document = DocumentRecord(
        source="test",
        path="cv.md",
        content_hash="doc-hash",
        chunks=[chunk(0, one_hot(0)), chunk(1, one_hot(1))],
    )
    session.add(document)
    await session.flush()

    query = one_hot(1)
    nearest = await session.scalars(
        select(ChunkRecord)
        .where(ChunkRecord.document_id == document.id)
        .order_by(ChunkRecord.embedding.cosine_distance(query))
    )

    assert [found.position for found in nearest] == [1, 0]


async def test_deleting_a_document_deletes_its_chunks(session: AsyncSession) -> None:
    document = DocumentRecord(
        source="test", path="about.md", content_hash="doc-hash", chunks=[chunk(0, one_hot(0))]
    )
    session.add(document)
    await session.flush()

    await session.delete(document)
    await session.flush()

    remaining = await session.scalar(
        select(func.count()).select_from(ChunkRecord).where(ChunkRecord.document_id == document.id)
    )
    assert remaining == 0
