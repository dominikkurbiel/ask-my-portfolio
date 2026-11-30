"""GET /api/debug/search on a real database with the sample content indexed."""

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import REPO_ROOT, Settings
from app.db import create_engine
from app.main import create_app
from app.modules.embeddings import FakeEmbedder
from app.modules.ingestion import (
    EMBEDDING_DIMENSIONS,
    DocumentRecord,
    index_documents,
    load_markdown_files,
)

pytestmark = pytest.mark.integration

SOURCE = "debug-search-test"


@pytest.fixture
async def client(database_url: str) -> AsyncIterator[AsyncClient]:
    embedder = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)
    engine = create_engine(database_url)
    sessions = async_sessionmaker(engine)
    async with sessions() as session, session.begin():
        files = load_markdown_files(REPO_ROOT / "content.example")
        await index_documents(session, embedder, source=SOURCE, files=files)

    app = create_app(Settings(environment="test", database_url=database_url), embedder=embedder)
    try:
        async with (
            app.router.lifespan_context(app),
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
        ):
            yield client
    finally:
        # The rows were committed, so remove them even if the test failed
        async with sessions() as session, session.begin():
            await session.execute(delete(DocumentRecord).where(DocumentRecord.source == SOURCE))
        await engine.dispose()


async def test_returns_the_closest_chunks_first(client: AsyncClient) -> None:
    response = await client.get(
        "/api/debug/search", params={"q": "invoices retries failed payments"}
    )

    assert response.status_code == 200
    hits = response.json()
    assert len(hits) == 5
    assert hits[0]["document_path"] == "cv.md"
    assert hits[0]["heading_path"][-1] == "Billing service"
    assert hits[0]["score"] >= hits[1]["score"]


async def test_limit_is_respected(client: AsyncClient) -> None:
    response = await client.get("/api/debug/search", params={"q": "React", "limit": 2})

    assert response.status_code == 200
    assert len(response.json()) == 2


@pytest.mark.parametrize("params", [{"q": ""}, {"q": "   "}, {"q": "React", "limit": 0}, {}])
async def test_invalid_queries_are_rejected(
    client: AsyncClient, params: dict[str, str | int]
) -> None:
    response = await client.get("/api/debug/search", params=params)

    assert response.status_code == 422
