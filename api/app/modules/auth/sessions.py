"""How long an admin session lasts: a fixed lifetime from sign-in, then sign in again."""

from datetime import datetime, timedelta

SESSION_TTL = timedelta(days=7)


def session_expires_at(now: datetime, ttl: timedelta = SESSION_TTL) -> datetime:
    _require_aware(now)
    return now + ttl


def is_session_active(expires_at: datetime, now: datetime) -> bool:
    """Active strictly before `expires_at`; from that instant on, the session is over."""
    _require_aware(expires_at)
    _require_aware(now)
    return now < expires_at


def _require_aware(moment: datetime) -> None:
    # A naive datetime is read as local time, which would silently shift every expiry
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("expected a timezone-aware datetime")
