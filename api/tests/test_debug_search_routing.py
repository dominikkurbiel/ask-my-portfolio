"""The debug search endpoint exists only outside production and never in the API contract."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.modules.embeddings import FakeEmbedder

UNREACHABLE_DB = "postgresql+psycopg://x:x@127.0.0.1:1/x"


async def test_debug_search_does_not_exist_in_production() -> None:
    app = create_app(
        Settings(environment="production", database_url=UNREACHABLE_DB), embedder=FakeEmbedder()
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/debug/search", params={"q": "React"})

    assert response.status_code == 404


def test_debug_search_is_not_in_the_openapi_schema() -> None:
    app = create_app(
        Settings(environment="development", database_url=UNREACHABLE_DB), embedder=FakeEmbedder()
    )

    assert "/api/debug/search" not in app.openapi()["paths"]


def test_without_configuration_the_app_runs_as_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    settings = Settings(_env_file=None, database_url=UNREACHABLE_DB)  # pyright: ignore[reportCallIssue]
    app = create_app(settings, embedder=FakeEmbedder())

    paths = {getattr(route, "path", "") for route in app.routes}
    assert settings.environment == "production"
    assert "/api/debug/search" not in paths
    assert "/api/docs" not in paths
