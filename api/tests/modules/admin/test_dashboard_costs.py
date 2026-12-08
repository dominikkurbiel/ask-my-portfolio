"""Dashboard costs: UTC day windows, gap-filled daily costs per origin, and the budget gauge.

Money is always `Decimal`, never float, so sums are exact.
"""

from dataclasses import FrozenInstanceError
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.modules.admin import (
    BudgetLevel,
    DailyCost,
    budget_level,
    budget_share,
    fill_daily_costs,
    window_start,
)
from app.modules.telemetry import RequestOrigin

NOW = datetime(2026, 12, 8, 15, 30, tzinfo=UTC)
TODAY = date(2026, 12, 8)
ZERO = Decimal("0")


def zero_day(day: date) -> DailyCost:
    return DailyCost(day=day, chat_usd=ZERO, eval_answer_usd=ZERO, eval_judge_usd=ZERO)


# window_start


def test_window_of_one_day_starts_at_midnight_utc_today() -> None:
    assert window_start(NOW, 1) == datetime(2026, 12, 8, 0, 0, tzinfo=UTC)


def test_window_of_thirty_days_includes_today_and_twenty_nine_days_before() -> None:
    assert window_start(NOW, 30) == datetime(2026, 11, 9, 0, 0, tzinfo=UTC)


def test_window_of_seven_days_crosses_a_month_boundary() -> None:
    now = datetime(2026, 12, 3, 8, 0, tzinfo=UTC)

    assert window_start(now, 7) == datetime(2026, 11, 27, 0, 0, tzinfo=UTC)


def test_window_crosses_a_year_boundary() -> None:
    now = datetime(2027, 1, 2, 23, 59, tzinfo=UTC)

    assert window_start(now, 3) == datetime(2026, 12, 31, 0, 0, tzinfo=UTC)


def test_now_at_exact_midnight_utc_starts_the_window_at_that_midnight() -> None:
    now = datetime(2026, 12, 8, 0, 0, tzinfo=UTC)

    assert window_start(now, 1) == now


def test_now_in_another_timezone_is_converted_to_utc_first() -> None:
    now = datetime(2026, 12, 9, 0, 30, tzinfo=timezone(timedelta(hours=2)))

    assert window_start(now, 1) == datetime(2026, 12, 8, 0, 0, tzinfo=UTC)


def test_now_behind_utc_can_already_be_tomorrow_in_utc() -> None:
    now = datetime(2026, 12, 8, 20, 0, tzinfo=timezone(timedelta(hours=-5)))

    assert window_start(now, 1) == datetime(2026, 12, 9, 0, 0, tzinfo=UTC)


def test_window_start_is_timezone_aware_utc() -> None:
    now = datetime(2026, 12, 9, 0, 30, tzinfo=timezone(timedelta(hours=2)))

    start = window_start(now, 1)

    assert start.utcoffset() == timedelta(0)
    assert start.tzinfo is not None


def test_naive_now_is_rejected() -> None:
    with pytest.raises(ValueError):
        window_start(datetime(2026, 12, 8, 15, 30), 1)


@pytest.mark.parametrize("days", [0, -1, -30])
def test_window_of_fewer_than_one_day_is_rejected(days: int) -> None:
    with pytest.raises(ValueError):
        window_start(NOW, days)


# DailyCost value object


def test_daily_cost_is_frozen() -> None:
    cost = zero_day(TODAY)
    field = "chat_usd"

    with pytest.raises(FrozenInstanceError):
        setattr(cost, field, Decimal("1"))


# fill_daily_costs


def test_no_rows_give_one_zero_entry_per_day() -> None:
    costs = fill_daily_costs([], today=TODAY, days=3)

    assert costs == [
        zero_day(date(2026, 12, 6)),
        zero_day(date(2026, 12, 7)),
        zero_day(date(2026, 12, 8)),
    ]


@pytest.mark.parametrize("days", [1, 7, 30, 90])
def test_returns_exactly_days_entries(days: int) -> None:
    costs = fill_daily_costs([], today=TODAY, days=days)

    assert len(costs) == days


def test_entries_are_oldest_first_and_end_with_today() -> None:
    costs = fill_daily_costs([], today=TODAY, days=30)

    assert costs[0].day == date(2026, 11, 9)
    assert costs[-1].day == TODAY
    assert [c.day for c in costs] == sorted(c.day for c in costs)


def test_entries_are_consecutive_days_across_a_month_boundary() -> None:
    costs = fill_daily_costs([], today=date(2026, 3, 2), days=4)

    assert [c.day for c in costs] == [
        date(2026, 2, 27),
        date(2026, 2, 28),
        date(2026, 3, 1),
        date(2026, 3, 2),
    ]


def test_each_origin_goes_to_its_own_field() -> None:
    rows = [
        (TODAY, RequestOrigin.CHAT, Decimal("0.01")),
        (TODAY, RequestOrigin.EVAL_ANSWER, Decimal("0.02")),
        (TODAY, RequestOrigin.EVAL_JUDGE, Decimal("0.03")),
    ]

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs == [
        DailyCost(
            day=TODAY,
            chat_usd=Decimal("0.01"),
            eval_answer_usd=Decimal("0.02"),
            eval_judge_usd=Decimal("0.03"),
        )
    ]


def test_plain_string_origins_are_accepted() -> None:
    rows = [(TODAY, "chat", Decimal("0.5")), (TODAY, "eval_judge", Decimal("0.25"))]

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs[0].chat_usd == Decimal("0.5")
    assert costs[0].eval_judge_usd == Decimal("0.25")


def test_days_without_rows_are_filled_with_zeros_between_days_with_rows() -> None:
    rows = [
        (date(2026, 12, 6), "chat", Decimal("1.00")),
        (date(2026, 12, 8), "chat", Decimal("2.00")),
    ]

    costs = fill_daily_costs(rows, today=TODAY, days=3)

    assert costs[0].chat_usd == Decimal("1.00")
    assert costs[1] == zero_day(date(2026, 12, 7))
    assert costs[2].chat_usd == Decimal("2.00")


def test_origins_without_rows_on_a_day_are_zero() -> None:
    rows = [(TODAY, "chat", Decimal("0.40"))]

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs[0].eval_answer_usd == ZERO
    assert costs[0].eval_judge_usd == ZERO


def test_rows_in_any_order_land_on_the_right_day() -> None:
    rows = [
        (date(2026, 12, 8), "eval_answer", Decimal("0.3")),
        (date(2026, 12, 6), "chat", Decimal("0.1")),
        (date(2026, 12, 7), "eval_judge", Decimal("0.2")),
    ]

    costs = fill_daily_costs(rows, today=TODAY, days=3)

    assert costs == [
        DailyCost(date(2026, 12, 6), Decimal("0.1"), ZERO, ZERO),
        DailyCost(date(2026, 12, 7), ZERO, ZERO, Decimal("0.2")),
        DailyCost(date(2026, 12, 8), ZERO, Decimal("0.3"), ZERO),
    ]


def test_several_rows_for_the_same_day_and_origin_are_summed() -> None:
    rows = [
        (TODAY, "chat", Decimal("0.10")),
        (TODAY, "chat", Decimal("0.05")),
        (TODAY, "chat", Decimal("0.01")),
    ]

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs[0].chat_usd == Decimal("0.16")


def test_sums_are_exact_decimals() -> None:
    rows = [(TODAY, "chat", Decimal("0.1")), (TODAY, "chat", Decimal("0.2"))]

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs[0].chat_usd == Decimal("0.3")
    assert isinstance(costs[0].chat_usd, Decimal)


def test_tiny_per_token_costs_keep_full_precision() -> None:
    rows = [(TODAY, "chat", Decimal("0.000001"))] * 3

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs[0].chat_usd == Decimal("0.000003")


def test_all_fields_are_decimals_on_empty_days() -> None:
    cost = fill_daily_costs([], today=TODAY, days=1)[0]

    assert isinstance(cost.chat_usd, Decimal)
    assert isinstance(cost.eval_answer_usd, Decimal)
    assert isinstance(cost.eval_judge_usd, Decimal)


def test_rows_before_the_window_are_ignored() -> None:
    rows = [(date(2026, 12, 5), "chat", Decimal("9.99"))]

    costs = fill_daily_costs(rows, today=TODAY, days=3)

    assert all(c == zero_day(c.day) for c in costs)
    assert [c.day for c in costs] == [date(2026, 12, 6), date(2026, 12, 7), TODAY]


def test_rows_after_today_are_ignored() -> None:
    rows = [(date(2026, 12, 9), "chat", Decimal("9.99"))]

    costs = fill_daily_costs(rows, today=TODAY, days=3)

    assert all(c == zero_day(c.day) for c in costs)
    assert costs[-1].day == TODAY


def test_rows_on_the_first_day_of_the_window_are_included() -> None:
    rows = [(date(2026, 12, 6), "eval_judge", Decimal("0.07"))]

    costs = fill_daily_costs(rows, today=TODAY, days=3)

    assert costs[0].eval_judge_usd == Decimal("0.07")


def test_rows_with_an_unknown_origin_are_ignored() -> None:
    rows = [
        (TODAY, "ingestion", Decimal("5.00")),
        (TODAY, "", Decimal("5.00")),
        (TODAY, "chat", Decimal("0.20")),
    ]

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs == [DailyCost(TODAY, Decimal("0.20"), ZERO, ZERO)]


def test_rows_can_be_any_iterable() -> None:
    rows = iter([(TODAY, "chat", Decimal("0.42"))])

    costs = fill_daily_costs(rows, today=TODAY, days=1)

    assert costs[0].chat_usd == Decimal("0.42")


@pytest.mark.parametrize("days", [0, -1, -7])
def test_fill_with_fewer_than_one_day_is_rejected(days: int) -> None:
    with pytest.raises(ValueError):
        fill_daily_costs([], today=TODAY, days=days)


# BudgetLevel


def test_budget_levels_have_stable_string_values() -> None:
    assert BudgetLevel.OK == "ok"
    assert BudgetLevel.WARNING == "warning"
    assert BudgetLevel.EXCEEDED == "exceeded"


# budget_level


@pytest.mark.parametrize(
    ("spent", "expected"),
    [
        ("0", BudgetLevel.OK),
        ("0.79", BudgetLevel.OK),
        ("0.7999", BudgetLevel.OK),
        ("0.80", BudgetLevel.WARNING),
        ("0.99", BudgetLevel.WARNING),
        ("0.9999", BudgetLevel.WARNING),
        ("1.00", BudgetLevel.EXCEEDED),
        ("1.01", BudgetLevel.EXCEEDED),
        ("5", BudgetLevel.EXCEEDED),
    ],
)
def test_budget_level_boundaries_for_a_budget_of_one_dollar(
    spent: str, expected: BudgetLevel
) -> None:
    assert budget_level(Decimal(spent), Decimal("1.00")) == expected


@pytest.mark.parametrize(
    ("spent", "expected"),
    [
        ("1.99", BudgetLevel.OK),
        ("1.999999", BudgetLevel.OK),
        ("2.00", BudgetLevel.WARNING),
        ("2.49", BudgetLevel.WARNING),
        ("2.50", BudgetLevel.EXCEEDED),
        ("2.51", BudgetLevel.EXCEEDED),
    ],
)
def test_budget_level_boundaries_for_a_non_round_budget(spent: str, expected: BudgetLevel) -> None:
    assert budget_level(Decimal(spent), Decimal("2.50")) == expected


def test_zero_budget_is_exceeded_even_when_nothing_was_spent() -> None:
    assert budget_level(ZERO, ZERO) == BudgetLevel.EXCEEDED


def test_zero_budget_is_exceeded_when_something_was_spent() -> None:
    assert budget_level(Decimal("0.01"), ZERO) == BudgetLevel.EXCEEDED


# budget_share


def test_budget_share_is_spent_divided_by_budget() -> None:
    assert budget_share(Decimal("0.25"), Decimal("1.00")) == Decimal("0.25")


def test_budget_share_of_nothing_spent_is_zero() -> None:
    assert budget_share(ZERO, Decimal("2.50")) == ZERO


def test_budget_share_for_a_non_round_budget() -> None:
    assert budget_share(Decimal("2.00"), Decimal("2.50")) == Decimal("0.8")


def test_budget_share_at_the_budget_is_one() -> None:
    assert budget_share(Decimal("2.50"), Decimal("2.50")) == Decimal("1")


def test_budget_share_is_not_capped_when_over_budget() -> None:
    assert budget_share(Decimal("1.50"), Decimal("1.00")) == Decimal("1.5")


def test_budget_share_is_a_decimal() -> None:
    assert isinstance(budget_share(Decimal("1"), Decimal("3")), Decimal)


def test_budget_share_is_none_for_a_zero_budget() -> None:
    assert budget_share(ZERO, ZERO) is None


def test_budget_share_is_none_for_a_zero_budget_with_spending() -> None:
    assert budget_share(Decimal("0.30"), ZERO) is None
