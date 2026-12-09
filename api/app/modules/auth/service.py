"""Admin sessions in the database: start one after sign-in, find it on each request, end it."""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.auth.access import is_admin
from app.modules.auth.models import AdminSessionRecord
from app.modules.auth.port import GitHubUser
from app.modules.auth.sessions import is_session_active, session_expires_at
from app.modules.auth.tokens import hash_session_token, new_session_token


@dataclass(frozen=True)
class AdminIdentity:
    """The admin behind a request, as the admin endpoints see them."""

    github_user_id: int
    github_login: str
    expires_at: datetime


async def start_session(session: AsyncSession, user: GitHubUser, now: datetime) -> str:
    """Store a new session for `user` and return its token (the cookie value). The caller commits.

    A new token on every sign-in, never a reused one (no session fixation). Expired sessions are
    deleted on the way, so the table stays small without a scheduled job.
    """
    await session.execute(delete(AdminSessionRecord).where(AdminSessionRecord.expires_at <= now))
    token = new_session_token()
    session.add(
        AdminSessionRecord(
            token_hash=hash_session_token(token),
            github_user_id=user.id,
            github_login=user.login,
            expires_at=session_expires_at(now),
        )
    )
    return token


async def find_admin(
    session: AsyncSession, token: str, now: datetime, allowed_ids: frozenset[int]
) -> AdminIdentity | None:
    """The admin a session token belongs to, or None.

    None for an unknown or expired token, and for a user no longer on the allowlist: removing an
    id from ADMIN_GITHUB_IDS locks them out at once, even with a session still open.
    """
    record = await session.scalar(
        select(AdminSessionRecord).where(AdminSessionRecord.token_hash == hash_session_token(token))
    )
    if (
        record is None
        or not is_session_active(record.expires_at, now)
        or not is_admin(record.github_user_id, allowed_ids)
    ):
        return None
    return AdminIdentity(
        github_user_id=record.github_user_id,
        github_login=record.github_login,
        expires_at=record.expires_at,
    )


async def end_session(session: AsyncSession, token: str) -> None:
    """Delete the session (sign-out). Unknown tokens are ignored. The caller commits."""
    await session.execute(
        delete(AdminSessionRecord).where(AdminSessionRecord.token_hash == hash_session_token(token))
    )
