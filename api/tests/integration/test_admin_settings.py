"""GET and PATCH /api/admin/settings on a real database, as a signed-in admin."""

import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import create_engine
from app.main import create_app
from app.modules.auth import AdminSessionRecord, GitHubUser, start_session
from app.modules.embeddings import FakeEmbedder
from app.modules.guardrails import AppSettingsRecord, RuntimeSettings, load_runtime_settings
from app.modules.ingestion import EMBEDDING_DIMENSIONS
from app.modules.llm import DEFAULT_MODEL, MODELS

pytestmark = pytest.mark.integration

ADMIN = GitHubUser(id=1234, login="jane-doe")
OTHER_MODEL = next(model for model in MODELS if model != DEFAULT_MODEL)


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    yield maker
    async with maker() as session, session.begin():
        # Other tests expect the defaults: no stored settings
        await session.execute(delete(AppSettingsRecord))
        await session.execute(delete(AdminSessionRecord))
    await engine.dispose()


@pytest.fixture
async def client(
    database_url: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> AsyncIterator[AsyncClient]:
    app = create_app(
        Settings(
            environment="test",
            database_url=database_url,
            anthropic_api_key=None,
            github_client_id=None,
            github_client_secret=None,
            admin_github_ids=frozenset({ADMIN.id}),
        ),
        embedder=FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client,
    ):
        yield client


async def sign_in(client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
    async with sessionmaker() as session, session.begin():
        token = await start_session(session, ADMIN, datetime.now(UTC))
    client.cookies.set("admin_session", token)


async def stored(sessionmaker: async_sessionmaker[AsyncSession]) -> RuntimeSettings:
    """What the assistant itself will read on its next question."""
    async with sessionmaker() as session:
        return await load_runtime_settings(session)


# Access


async def test_settings_need_a_signed_in_admin(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    assert (await client.get("/api/admin/settings")).status_code == 401
    response = await client.patch("/api/admin/settings", json={"enabled": False})

    assert response.status_code == 401
    assert (await stored(sessionmaker)).enabled is True


# Reading


async def test_settings_start_at_the_defaults_with_the_models_to_pick_from(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.get("/api/admin/settings")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["model"] == DEFAULT_MODEL
    assert body["daily_budget_usd"] == "1.00"
    assert body["enabled"] is True
    assert body["max_daily_budget_usd"] == "20"
    assert {model["id"] for model in body["models"]} == set(MODELS)
    assert all(isinstance(model["input_usd_per_mtok"], str) for model in body["models"])


# Changing


async def test_a_change_is_stored_and_read_by_the_assistant(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.patch("/api/admin/settings", json={"daily_budget_usd": "2.50"})

    assert response.status_code == 200
    assert response.json()["daily_budget_usd"] == "2.50"
    settings = await stored(sessionmaker)
    assert settings.daily_budget_usd == Decimal("2.50")
    # Left out, so unchanged
    assert settings.model == DEFAULT_MODEL
    assert settings.enabled is True


async def test_every_setting_can_change_at_once_and_again(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await sign_in(client, sessionmaker)

    first = await client.patch(
        "/api/admin/settings",
        json={"model": OTHER_MODEL, "daily_budget_usd": "0", "enabled": False},
    )
    second = await client.patch("/api/admin/settings", json={"enabled": True})

    assert first.status_code == second.status_code == 200
    assert await stored(sessionmaker) == RuntimeSettings(
        model=OTHER_MODEL, daily_budget_usd=Decimal("0"), enabled=True
    )


async def test_an_empty_update_changes_nothing(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.patch("/api/admin/settings", json={})

    assert response.status_code == 200
    assert response.json()["daily_budget_usd"] == "1.00"


async def test_a_change_is_logged_with_the_admin_who_made_it(
    client: AsyncClient,
    sessionmaker: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    await sign_in(client, sessionmaker)

    with caplog.at_level(logging.INFO, logger="app.modules.admin.router"):
        await client.patch("/api/admin/settings", json={"enabled": False})

    assert any(
        ADMIN.login in record.getMessage() and "enabled" in record.getMessage()
        for record in caplog.records
    )


# Rejecting


async def test_one_bad_value_rejects_the_whole_update_and_says_why(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.patch(
        "/api/admin/settings", json={"model": OTHER_MODEL, "daily_budget_usd": "50"}
    )

    assert response.status_code == 400
    assert list(response.json()["errors"]) == ["daily_budget_usd"]
    assert (await stored(sessionmaker)).model == DEFAULT_MODEL


async def test_a_change_sent_from_another_website_is_refused(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.patch(
        "/api/admin/settings", json={"enabled": False}, headers={"Sec-Fetch-Site": "cross-site"}
    )

    assert response.status_code == 403
    assert (await stored(sessionmaker)).enabled is True


@pytest.mark.parametrize(
    "budget",
    ["1e1", "0.001", "-0", " 2.50", "2.5.0"],
)
async def test_a_budget_must_be_written_in_dollars_and_cents(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], budget: str
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.patch("/api/admin/settings", json={"daily_budget_usd": budget})

    assert response.status_code == 400
    assert list(response.json()["errors"]) == ["daily_budget_usd"]


@pytest.mark.parametrize(
    "body",
    [
        {"enabled": "false"},  # strict: a string is not a bool
        {"daily_budget_usd": 2.5},  # money as a JSON number would be a float
        {"theme": "dark"},  # not a setting
    ],
)
async def test_a_wrongly_typed_or_unknown_field_is_rejected(
    client: AsyncClient, sessionmaker: async_sessionmaker[AsyncSession], body: dict[str, object]
) -> None:
    await sign_in(client, sessionmaker)

    response = await client.patch("/api/admin/settings", json=body)

    assert response.status_code == 422
    assert (await stored(sessionmaker)).enabled is True
