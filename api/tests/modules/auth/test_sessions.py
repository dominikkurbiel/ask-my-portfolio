from datetime import UTC, datetime, timedelta, timezone

import pytest

from app.modules.auth import SESSION_TTL, is_session_active, session_expires_at

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
NAIVE_NOW = datetime(2026, 12, 7, 12, 0)  # deliberately naive: no tzinfo


def test_session_ttl_is_seven_days() -> None:
    assert timedelta(days=7) == SESSION_TTL


# Expiry time


def test_session_expires_after_default_ttl() -> None:
    expires_at = session_expires_at(NOW)

    assert expires_at == datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def test_session_expires_after_given_ttl() -> None:
    expires_at = session_expires_at(NOW, ttl=timedelta(hours=1))

    assert expires_at == datetime(2026, 12, 7, 13, 0, tzinfo=UTC)


def test_session_expiry_is_timezone_aware() -> None:
    expires_at = session_expires_at(NOW)

    assert expires_at.tzinfo is not None


def test_session_expiry_accepts_non_utc_aware_time() -> None:
    warsaw_now = datetime(2026, 12, 7, 13, 0, tzinfo=timezone(timedelta(hours=1)))

    expires_at = session_expires_at(warsaw_now)

    assert expires_at == datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def test_session_expiry_rejects_naive_time() -> None:
    with pytest.raises(ValueError):
        session_expires_at(NAIVE_NOW)


# Is the session still active


@pytest.mark.parametrize(
    ("now", "active"),
    [
        (NOW - timedelta(days=1), True),
        (NOW - timedelta(microseconds=1), True),
        (NOW, False),
        (NOW + timedelta(microseconds=1), False),
        (NOW + timedelta(days=1), False),
    ],
    ids=["day_before", "just_before", "exactly_at_expiry", "just_after", "day_after"],
)
def test_session_is_active_only_strictly_before_expiry(now: datetime, active: bool) -> None:
    assert is_session_active(expires_at=NOW, now=now) is active


def test_session_activity_compares_instants_across_timezones() -> None:
    one_hour_before_in_warsaw = datetime(2026, 12, 7, 12, 0, tzinfo=timezone(timedelta(hours=1)))

    assert is_session_active(expires_at=NOW, now=one_hour_before_in_warsaw) is True


@pytest.mark.parametrize(
    ("expires_at", "now"),
    [(NAIVE_NOW, NOW), (NOW, NAIVE_NOW), (NAIVE_NOW, NAIVE_NOW)],
    ids=["naive_expiry", "naive_now", "both_naive"],
)
def test_session_activity_rejects_naive_time(expires_at: datetime, now: datetime) -> None:
    with pytest.raises(ValueError):
        is_session_active(expires_at=expires_at, now=now)
