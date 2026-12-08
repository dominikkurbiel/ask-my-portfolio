"""The dashboard's pure logic: UTC day windows, gap-filled daily costs and the budget gauge.

No database and no clock here: callers pass `now` and the rows their query returned, so every
rule is unit-tested without either.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from enum import StrEnum

from app.modules.telemetry import RequestOrigin

# From this share of the daily budget on, the gauge warns
WARNING_SHARE = Decimal("0.8")

_ZERO = Decimal(0)


@dataclass(frozen=True)
class DailyCost:
    """What one UTC day cost, per origin."""

    day: date
    chat_usd: Decimal
    eval_answer_usd: Decimal
    eval_judge_usd: Decimal


class BudgetLevel(StrEnum):
    OK = "ok"
    WARNING = "warning"
    EXCEEDED = "exceeded"


def _check_days(days: int) -> None:
    if days < 1:
        raise ValueError("days must be at least 1")


def window_start(now: datetime, days: int) -> datetime:
    """Midnight UTC of the first of `days` whole UTC days that end with today."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    _check_days(days)
    today = now.astimezone(UTC).date()
    return datetime.combine(today - timedelta(days=days - 1), time(), tzinfo=UTC)


def fill_daily_costs(
    rows: Iterable[tuple[date, str, Decimal]], *, today: date, days: int
) -> list[DailyCost]:
    """One entry per day of the window, oldest first, with zeros for days nothing was spent.

    `rows` are (day, origin, cost) as a GROUP BY returns them. Rows outside the window or with
    an origin the dashboard doesn't chart are skipped.
    """
    _check_days(days)
    first = today - timedelta(days=days - 1)
    totals: dict[tuple[date, str], Decimal] = {}
    for day, origin, cost in rows:
        if first <= day <= today:
            totals[day, origin] = totals.get((day, origin), _ZERO) + cost

    def total(day: date, origin: RequestOrigin) -> Decimal:
        return totals.get((day, origin.value), _ZERO)

    return [
        DailyCost(
            day=day,
            chat_usd=total(day, RequestOrigin.CHAT),
            eval_answer_usd=total(day, RequestOrigin.EVAL_ANSWER),
            eval_judge_usd=total(day, RequestOrigin.EVAL_JUDGE),
        )
        for day in (first + timedelta(days=offset) for offset in range(days))
    ]


def budget_share(spent_usd: Decimal, budget_usd: Decimal) -> Decimal | None:
    """Spent as a fraction of the budget, not capped (1.5 is 150%); None for a zero budget."""
    if budget_usd == 0:
        return None
    return spent_usd / budget_usd


def budget_level(spent_usd: Decimal, budget_usd: Decimal) -> BudgetLevel:
    """The gauge's level. A zero budget lets the chat spend nothing, so it is always exceeded."""
    share = budget_share(spent_usd, budget_usd)
    if share is None or share >= 1:
        return BudgetLevel.EXCEEDED
    if share >= WARNING_SHARE:
        return BudgetLevel.WARNING
    return BudgetLevel.OK
