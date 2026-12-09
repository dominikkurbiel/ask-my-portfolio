"""Admin sign-in with GitHub (faked) on a real database: login, callback, me, logout."""

from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pytest
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import create_engine
from app.main import create_app
from app.modules.auth import (
    AdminSessionRecord,
    FakeGitHubOAuth,
    GitHubOAuthPort,
    GitHubUser,
    hash_session_token,
)
from app.modules.embeddings import FakeEmbedder
from app.modules.ingestion import EMBEDDING_DIMENSIONS

pytestmark = pytest.mark.integration

ADMIN = GitHubUser(id=1234, login="jane-doe")
STRANGER = GitHubUser(id=999, login="mallory")
CALLBACK = "http://localhost:3001/api/auth/github/callback"


@pytest.fixture(autouse=True)
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Autouse: every test starts and ends with no admin sessions, used or not."""
    engine = create_engine(database_url)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with maker() as session, session.begin():
        await session.execute(delete(AdminSessionRecord))
    yield maker
    async with maker() as session, session.begin():
        await session.execute(delete(AdminSessionRecord))
    await engine.dispose()


@pytest.fixture
def github() -> FakeGitHubOAuth:
    return FakeGitHubOAuth({"code-admin": ADMIN, "code-stranger": STRANGER})


@asynccontextmanager
async def client_for(
    database_url: str, github: GitHubOAuthPort | None, **settings: object
) -> AsyncGenerator[AsyncClient]:
    app = create_app(
        Settings(
            environment="test",
            database_url=database_url,
            anthropic_api_key=None,
            **{
                # Not from a developer's .env: no real OAuth App, a known allowlist and origin
                "github_client_id": None,
                "github_client_secret": None,
                "admin_github_ids": frozenset({ADMIN.id}),
                "public_url": "http://localhost:3001",
                **settings,
            },  # pyright: ignore[reportArgumentType]
        ),
        embedder=FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
        github=github,
    )
    async with (
        app.router.lifespan_context(app),
        # https: the client must send back cookies marked Secure, like a browser on https
        AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client,
    ):
        yield client


async def start_login(client: AsyncClient, next_path: str | None = None) -> str:
    """Open the login endpoint; return the state sent to GitHub (the browser keeps the cookie)."""
    params = {"next": next_path} if next_path is not None else {}
    response = await client.get("/api/auth/github/login", params=params)
    assert response.status_code == 303
    return parse_qs(urlsplit(response.headers["location"]).query)["state"][0]


async def sign_in(client: AsyncClient, code: str = "code-admin") -> Response:
    state = await start_login(client)
    return await client.get("/api/auth/github/callback", params={"code": code, "state": state})


def set_cookie_headers(response: Response) -> list[str]:
    return response.headers.get_list("set-cookie")


def session_cookie_header(response: Response) -> str:
    [header] = [h for h in set_cookie_headers(response) if h.startswith("admin_session=")]
    return header


async def session_count(sessionmaker: async_sessionmaker[AsyncSession]) -> int:
    async with sessionmaker() as session:
        return await session.scalar(select(func.count()).select_from(AdminSessionRecord)) or 0


# Login


async def test_login_redirects_to_github_with_state_and_callback(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github) as client:
        response = await client.get("/api/auth/github/login")

    assert response.status_code == 303
    query = parse_qs(urlsplit(response.headers["location"]).query)
    assert query["redirect_uri"] == [CALLBACK]
    [state_cookie] = [h for h in set_cookie_headers(response) if h.startswith("oauth_state=")]
    assert f"oauth_state={query['state'][0]}" in state_cookie
    assert "HttpOnly" in state_cookie
    assert "SameSite=lax" in state_cookie
    assert "Path=/api/auth/github" in state_cookie


async def test_login_without_oauth_app_goes_back_with_an_error(database_url: str) -> None:
    async with client_for(database_url, github=None) as client:
        response = await client.get("/api/auth/github/login")

    assert response.status_code == 303
    assert response.headers["location"] == "/admin?sign_in_error=unavailable"


# Callback


async def test_admin_signs_in_and_is_sent_to_the_panel(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        response = await sign_in(client)

    assert response.status_code == 303
    assert response.headers["location"] == "/admin"
    cookie = session_cookie_header(response)
    assert "HttpOnly" in cookie
    assert "SameSite=lax" in cookie
    assert "Path=/api" in cookie
    assert "Secure" not in cookie  # http://localhost in development
    assert github.calls == [("code-admin", CALLBACK)]
    assert await session_count(sessionmaker) == 1


async def test_session_cookie_is_secure_behind_https(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github, public_url="https://portfolio.example") as client:
        response = await sign_in(client)

    assert "Secure" in session_cookie_header(response)
    assert github.calls == [("code-admin", "https://portfolio.example/api/auth/github/callback")]


async def test_only_the_token_hash_is_stored(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        await sign_in(client)
        token = client.cookies["admin_session"]

    async with sessionmaker() as session:
        record = await session.scalar(select(AdminSessionRecord))
    assert record is not None
    assert record.token_hash == hash_session_token(token)
    assert (record.github_user_id, record.github_login) == (ADMIN.id, ADMIN.login)


async def test_sign_in_returns_to_the_requested_admin_page(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github) as client:
        state = await start_login(client, next_path="/admin/costs?days=7")
        response = await client.get(
            "/api/auth/github/callback", params={"code": "code-admin", "state": state}
        )

    assert response.headers["location"] == "/admin/costs?days=7"


async def test_sign_in_ignores_a_next_page_outside_the_panel(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github) as client:
        state = await start_login(client, next_path="//evil.example")
        response = await client.get(
            "/api/auth/github/callback", params={"code": "code-admin", "state": state}
        )

    assert response.headers["location"] == "/admin"


@pytest.mark.parametrize(
    ("state", "code"),
    [("wrong-state", "code-admin"), (None, "code-admin"), ("<from login>", None)],
    ids=["wrong_state", "no_state", "no_code"],
)
async def test_callback_rejects_a_sign_in_this_browser_did_not_start(
    database_url: str,
    github: FakeGitHubOAuth,
    sessionmaker: async_sessionmaker[AsyncSession],
    state: str | None,
    code: str | None,
) -> None:
    async with client_for(database_url, github) as client:
        real_state = await start_login(client)
        params = {
            "state": real_state if state == "<from login>" else state,
            "code": code,
        }
        response = await client.get(
            "/api/auth/github/callback", params={k: v for k, v in params.items() if v}
        )

    assert response.headers["location"] == "/admin?sign_in_error=state"
    assert github.calls == []  # the code is never even exchanged
    assert await session_count(sessionmaker) == 0


async def test_callback_without_the_state_cookie_is_rejected(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    # An attacker's own valid state, sent to a victim's browser that never started a login
    async with client_for(database_url, github) as attacker:
        attacker_state = await start_login(attacker)
    async with client_for(database_url, github) as victim:
        response = await victim.get(
            "/api/auth/github/callback", params={"code": "code-admin", "state": attacker_state}
        )

    assert response.headers["location"] == "/admin?sign_in_error=state"


async def test_state_cookie_is_cleared_after_the_callback(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github) as client:
        state = await start_login(client)
        await client.get("/api/auth/github/callback", params={"code": "code-admin", "state": state})
        # Replaying the same callback (e.g. from browser history) no longer works
        replay = await client.get(
            "/api/auth/github/callback", params={"code": "code-admin", "state": state}
        )

    assert replay.headers["location"] == "/admin?sign_in_error=state"


async def test_github_failure_goes_back_with_an_error(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        response = await sign_in(client, code="code-expired")

    assert response.headers["location"] == "/admin?sign_in_error=github"
    assert "admin_session" not in client.cookies
    assert await session_count(sessionmaker) == 0


async def test_github_user_outside_the_allowlist_is_refused(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        response = await sign_in(client, code="code-stranger")

    assert response.headers["location"] == "/admin?sign_in_error=forbidden"
    assert await session_count(sessionmaker) == 0


# Me


async def test_me_returns_the_signed_in_admin(database_url: str, github: FakeGitHubOAuth) -> None:
    async with client_for(database_url, github) as client:
        await sign_in(client)
        response = await client.get("/api/auth/me")

    assert response.status_code == 200
    body = response.json()
    assert (body["login"], body["github_user_id"]) == (ADMIN.login, ADMIN.id)
    assert response.headers["cache-control"] == "no-store"


async def test_me_without_a_session_is_unauthorized(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github) as client:
        response = await client.get("/api/auth/me")

    assert response.status_code == 401


async def test_me_with_an_unknown_token_is_unauthorized(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github) as client:
        client.cookies.set("admin_session", "made-up-token")
        response = await client.get("/api/auth/me")

    assert response.status_code == 401


async def test_expired_session_is_unauthorized(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        await sign_in(client)
        async with sessionmaker() as session, session.begin():
            await session.execute(
                update(AdminSessionRecord).values(
                    expires_at=datetime.now(UTC) - timedelta(seconds=1)
                )
            )
        response = await client.get("/api/auth/me")

    assert response.status_code == 401


async def test_admin_removed_from_the_allowlist_loses_access_at_once(
    database_url: str, github: FakeGitHubOAuth
) -> None:
    async with client_for(database_url, github) as client:
        await sign_in(client)
        token = client.cookies["admin_session"]
    async with client_for(database_url, github, admin_github_ids=frozenset[int]()) as client:
        client.cookies.set("admin_session", token)
        response = await client.get("/api/auth/me")

    assert response.status_code == 401


async def test_signing_in_clears_expired_sessions(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with sessionmaker() as session, session.begin():
        session.add(
            AdminSessionRecord(
                token_hash="0" * 64,
                github_user_id=ADMIN.id,
                github_login=ADMIN.login,
                expires_at=datetime.now(UTC) - timedelta(days=1),
            )
        )
    async with client_for(database_url, github) as client:
        await sign_in(client)

    assert await session_count(sessionmaker) == 1


# Logout


async def test_logout_ends_the_session(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        await sign_in(client)
        token = client.cookies["admin_session"]
        response = await client.post("/api/auth/logout")
        # Even if the old cookie was kept somewhere, it no longer works
        client.cookies.set("admin_session", token)
        after = await client.get("/api/auth/me")

    assert response.status_code == 204
    assert 'admin_session=""' in session_cookie_header(response)
    assert after.status_code == 401
    assert await session_count(sessionmaker) == 0


async def test_another_site_cannot_sign_the_admin_out(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        await sign_in(client)
        # What a browser sends for a form on another site posting here
        response = await client.post("/api/auth/logout", headers={"Sec-Fetch-Site": "cross-site"})
        after = await client.get("/api/auth/me")

    assert response.status_code == 403
    assert "set-cookie" not in response.headers
    assert after.status_code == 200
    assert await session_count(sessionmaker) == 1


async def test_the_panel_itself_can_sign_out(
    database_url: str, github: FakeGitHubOAuth, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(database_url, github) as client:
        await sign_in(client)
        response = await client.post("/api/auth/logout", headers={"Sec-Fetch-Site": "same-origin"})

    assert response.status_code == 204
    assert await session_count(sessionmaker) == 0


async def test_logout_without_a_session_is_fine(database_url: str, github: FakeGitHubOAuth) -> None:
    async with client_for(database_url, github) as client:
        response = await client.post("/api/auth/logout")

    assert response.status_code == 204
