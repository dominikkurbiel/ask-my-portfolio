"""Admin sign-in with GitHub: /api/auth/github/login -> github.com -> /api/auth/github/callback.

Login and callback are browser navigations, not API calls: they answer with redirects and are
left out of the OpenAPI schema. `me` and `logout` are ordinary endpoints for the web client.

Cookies are HttpOnly (page scripts can't read them), SameSite=Lax (not sent with requests other
sites start, except plain link clicks, which the GitHub callback is) and Secure behind https.
"""

import logging
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.http import reject_cross_site
from app.modules.auth.access import is_admin
from app.modules.auth.port import GitHubOAuthPort, OAuthError
from app.modules.auth.redirects import DEFAULT_ADMIN_PATH, safe_admin_redirect
from app.modules.auth.service import AdminIdentity, end_session, find_admin, start_session
from app.modules.auth.sessions import SESSION_TTL
from app.modules.auth.tokens import new_oauth_state, oauth_state_matches

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

SESSION_COOKIE = "admin_session"
STATE_COOKIE = "oauth_state"
NEXT_COOKIE = "oauth_next"
CALLBACK_PATH = "/api/auth/github/callback"
# The sign-in cookies only need to reach the callback, and only for a few minutes
_SIGN_IN_COOKIE_PATH = "/api/auth/github"
_SIGN_IN_COOKIE_SECONDS = 10 * 60


class AdminMe(BaseModel):
    login: str
    github_user_id: int
    session_expires_at: datetime


def _now() -> datetime:
    return datetime.now(UTC)


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _secure(settings: Settings) -> bool:
    return settings.public_url.startswith("https://")


def _redirect_uri(settings: Settings) -> str:
    return settings.public_url.rstrip("/") + CALLBACK_PATH


def _sign_in_failed(reason: str) -> RedirectResponse:
    """Back to the panel with a short reason it can show; the details stay in the log."""
    return RedirectResponse(
        f"{DEFAULT_ADMIN_PATH}?sign_in_error={reason}", status_code=status.HTTP_303_SEE_OTHER
    )


async def require_admin(request: Request) -> AdminIdentity:
    """FastAPI dependency for every admin endpoint: the signed-in admin, or 401."""
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        sessionmaker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
        async with sessionmaker() as session:
            admin = await find_admin(session, token, _now(), _settings(request).admin_github_ids)
        if admin is not None:
            return admin
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in to the admin panel")


@router.get("/github/login", name="signInWithGitHub", include_in_schema=False)
async def sign_in(request: Request, next: str | None = None) -> RedirectResponse:
    github: GitHubOAuthPort | None = request.app.state.github
    if github is None:
        logger.warning("Admin sign-in is off: set GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET")
        return _sign_in_failed("unavailable")
    settings = _settings(request)
    state = new_oauth_state()
    response = RedirectResponse(
        github.authorization_url(state, _redirect_uri(settings)),
        status_code=status.HTTP_303_SEE_OTHER,
    )
    for name, value in ((STATE_COOKIE, state), (NEXT_COOKIE, safe_admin_redirect(next))):
        response.set_cookie(
            name,
            value,
            max_age=_SIGN_IN_COOKIE_SECONDS,
            path=_SIGN_IN_COOKIE_PATH,
            secure=_secure(settings),
            httponly=True,
            samesite="lax",
        )
    return response


@router.get("/github/callback", name="gitHubCallback", include_in_schema=False)
async def callback(
    request: Request, code: str | None = None, state: str | None = None
) -> RedirectResponse:
    response = await _finish_sign_in(request, code, state)
    # One-time values: gone whatever the outcome
    for name in (STATE_COOKIE, NEXT_COOKIE):
        response.delete_cookie(name, path=_SIGN_IN_COOKIE_PATH)
    return response


async def _finish_sign_in(
    request: Request, code: str | None, state: str | None
) -> RedirectResponse:
    github: GitHubOAuthPort | None = request.app.state.github
    if github is None:
        return _sign_in_failed("unavailable")
    if not oauth_state_matches(request.cookies.get(STATE_COOKIE), state) or not code:
        # A callback this browser didn't start (login CSRF), a stale tab, or a denied consent
        logger.warning("Admin sign-in rejected: state mismatch or no code")
        return _sign_in_failed("state")
    settings = _settings(request)
    try:
        user = await github.exchange_code(code, _redirect_uri(settings))
    except OAuthError as error:
        logger.warning("Admin sign-in failed at GitHub: %s", error)
        return _sign_in_failed("github")
    if not is_admin(user.id, settings.admin_github_ids):
        logger.warning("Admin sign-in refused for GitHub user %s (%d)", user.login, user.id)
        return _sign_in_failed("forbidden")

    sessionmaker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    async with sessionmaker() as session, session.begin():
        token = await start_session(session, user, _now())
    logger.info("Admin signed in: %s", user.login)

    response = RedirectResponse(
        safe_admin_redirect(request.cookies.get(NEXT_COOKIE)),
        status_code=status.HTTP_303_SEE_OTHER,
    )
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=int(SESSION_TTL.total_seconds()),
        path="/api",
        secure=_secure(settings),
        httponly=True,
        samesite="lax",
    )
    return response


@router.get(
    "/me",
    name="getCurrentAdmin",
    summary="The signed-in admin",
    responses={401: {"description": "Not signed in"}},
)
async def me(
    admin: Annotated[AdminIdentity, Depends(require_admin)], response: Response
) -> AdminMe:
    # Personal and per-session: never kept by a browser or proxy cache
    response.headers["Cache-Control"] = "no-store"
    return AdminMe(
        login=admin.github_login,
        github_user_id=admin.github_user_id,
        session_expires_at=admin.expires_at,
    )


@router.post(
    "/logout",
    name="signOut",
    summary="End the admin session",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(reject_cross_site)],
    responses={403: {"description": "Sent from another website"}},
)
async def sign_out(request: Request) -> Response:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        sessionmaker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
        async with sessionmaker() as session, session.begin():
            await end_session(session, token)
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(SESSION_COOKIE, path="/api")
    return response
