"""The `poe index` entry point: guards and the all-or-nothing transaction (real database)."""

from collections.abc import AsyncIterator, Sequence

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.db import create_engine
from app.modules.embeddings import FakeEmbedder, Vector
from app.modules.ingestion import EMBEDDING_DIMENSIONS, DocumentRecord, SourceFile
from app.modules.ingestion.cli import CONTENT_SOURCE, index_content

pytestmark = pytest.mark.integration

FILES = [
    SourceFile(path="about.md", text="# About\n\n## Hobbies\n\nClimbing.\n"),
    SourceFile(path="cv.md", text="# CV\n\n## Skills\n\nPython, TypeScript.\n"),
]


class FailingEmbedder(FakeEmbedder):
    """Works for the first document, then fails, like a crash in the middle of a run."""

    def __init__(self) -> None:
        super().__init__(dimensions=EMBEDDING_DIMENSIONS)
        self.batches = 0

    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.batches += 1
        if self.batches > 1:
            raise RuntimeError("embedding failed")
        return await super().embed_documents(texts)


@pytest.fixture
async def settings(database_url: str) -> AsyncIterator[Settings]:
    """index_content commits, so clean the content source up after each test."""
    yield Settings(environment="test", database_url=database_url)
    engine = create_engine(database_url)
    async with async_sessionmaker(engine)() as session, session.begin():
        await session.execute(delete(DocumentRecord).where(DocumentRecord.source == CONTENT_SOURCE))
    await engine.dispose()


async def stored_paths(settings: Settings) -> list[str]:
    engine = create_engine(settings.database_url)
    async with async_sessionmaker(engine)() as session:
        paths = await session.scalars(
            select(DocumentRecord.path)
            .where(DocumentRecord.source == CONTENT_SOURCE)
            .order_by(DocumentRecord.path)
        )
        result = list(paths)
    await engine.dispose()
    return result


async def test_a_successful_run_is_committed(settings: Settings) -> None:
    embedder = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)

    report = await index_content(settings, embedder, FILES)

    assert report.added == 2
    assert await stored_paths(settings) == ["about.md", "cv.md"]


async def test_a_failure_in_the_middle_saves_nothing(settings: Settings) -> None:
    with pytest.raises(RuntimeError, match="embedding failed"):
        await index_content(settings, FailingEmbedder(), FILES)

    assert await stored_paths(settings) == []


async def test_no_files_are_refused_so_the_index_is_not_wiped(settings: Settings) -> None:
    embedder = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)
    await index_content(settings, embedder, FILES)

    with pytest.raises(ValueError, match="allow-empty"):
        await index_content(settings, embedder, [])

    assert await stored_paths(settings) == ["about.md", "cv.md"]


async def test_no_files_with_allow_empty_remove_everything(settings: Settings) -> None:
    embedder = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)
    await index_content(settings, embedder, FILES)

    report = await index_content(settings, embedder, [], allow_empty=True)

    assert report.removed == 2
    assert await stored_paths(settings) == []
