"""Guardrails backed by the database: runtime settings, today's spending and the daily budget."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.guardrails import (
    DEFAULT_RUNTIME_SETTINGS,
    AppSettingsRecord,
    BudgetExceededError,
    RuntimeSettings,
    check_budget,
    estimate_max_cost_usd,
    load_runtime_settings,
    spent_today_usd,
)
from app.modules.llm import DEFAULT_MODEL, LLMRequest, SourceDocument
from app.modules.telemetry import LLMRequestRecord, RequestOrigin, RequestStatus

pytestmark = pytest.mark.integration

# A day far from the real clock, so rows other tests commit with created_at = now() never count
NOW = datetime(2031, 3, 10, 14, 30, tzinfo=UTC)
MIDNIGHT = datetime(2031, 3, 10, 0, 0, 0, tzinfo=UTC)

REQUEST = LLMRequest(
    model=DEFAULT_MODEL,
    system="You are the portfolio assistant of Jane Doe.",
    documents=(SourceDocument("chunk:1", "cv.md > Doświadczenie", "Zbudowała usługę płatności."),),
    question="Did she build a billing service?",
    max_tokens=1024,
)


def settings(budget: str) -> RuntimeSettings:
    return RuntimeSettings(model=DEFAULT_MODEL, daily_budget_usd=Decimal(budget), enabled=True)


async def add_request(
    session: AsyncSession,
    *,
    created_at: datetime,
    cost: Decimal,
    origin: RequestOrigin = RequestOrigin.CHAT,
) -> None:
    session.add(
        LLMRequestRecord(
            created_at=created_at,
            origin=origin,
            question="Did she build a billing service?",
            model=DEFAULT_MODEL,
            status=RequestStatus.OK,
            stop_reason="end_turn",
            error=None,
            input_tokens=100,
            output_tokens=10,
            cache_read_input_tokens=0,
            cache_write_5m_input_tokens=0,
            cache_write_1h_input_tokens=0,
            cost_usd=cost,
            time_to_first_token_ms=100,
            duration_ms=500,
            answer="Yes.",
            retrieved=[],
            sources=[],
        )
    )
    await session.flush()


# load_runtime_settings


async def test_load_runtime_settings_returns_defaults_when_no_row_is_stored(
    session: AsyncSession,
) -> None:
    loaded = await load_runtime_settings(session)

    assert loaded == DEFAULT_RUNTIME_SETTINGS


def setting(key: str, value: object) -> AppSettingsRecord:
    return AppSettingsRecord(key=key, value=value, updated_at=NOW)


async def test_load_runtime_settings_returns_the_stored_values(session: AsyncSession) -> None:
    session.add_all(
        [
            setting("model", "claude-sonnet-5-5"),
            # Money is stored as a string: a JSON number would be a float and lose exactness
            setting("daily_budget_usd", "2.35"),
            setting("enabled", False),
        ]
    )
    await session.flush()

    loaded = await load_runtime_settings(session)

    assert loaded == RuntimeSettings(
        model="claude-sonnet-5-5", daily_budget_usd=Decimal("2.35"), enabled=False
    )
    assert isinstance(loaded.daily_budget_usd, Decimal)


async def test_settings_that_are_not_stored_keep_their_defaults(session: AsyncSession) -> None:
    session.add(setting("enabled", False))
    await session.flush()

    loaded = await load_runtime_settings(session)

    assert loaded == RuntimeSettings(
        model=DEFAULT_RUNTIME_SETTINGS.model,
        daily_budget_usd=DEFAULT_RUNTIME_SETTINGS.daily_budget_usd,
        enabled=False,
    )


async def test_unknown_keys_are_ignored(session: AsyncSession) -> None:
    session.add(setting("theme", "dark"))
    await session.flush()

    assert await load_runtime_settings(session) == DEFAULT_RUNTIME_SETTINGS


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("model", "gpt-unknown"),  # not in the model registry
        ("model", 42),
        ("daily_budget_usd", "a lot"),
        ("daily_budget_usd", "-1"),  # a negative budget makes no sense
        ("daily_budget_usd", 1.5),  # a float, not an exact decimal string
    ],
)
async def test_invalid_stored_values_fall_back_to_their_defaults(
    session: AsyncSession, key: str, value: object
) -> None:
    session.add(setting(key, value))
    await session.flush()

    assert await load_runtime_settings(session) == DEFAULT_RUNTIME_SETTINGS


# The kill switch fails closed: a broken "enabled" row turns the assistant off, never on


@pytest.mark.parametrize(
    "value",
    [
        "yes",  # not a JSON boolean
        "false",  # a string, not the boolean false
        "true",  # a string, not the boolean true
        0,
        1,
        None,  # JSON null
        [],
        {},
    ],
)
async def test_invalid_enabled_value_disables_the_assistant(
    session: AsyncSession, value: object
) -> None:
    session.add(setting("enabled", value))
    await session.flush()

    loaded = await load_runtime_settings(session)

    assert loaded.enabled is False


async def test_invalid_enabled_value_leaves_the_other_settings_at_their_defaults(
    session: AsyncSession,
) -> None:
    session.add(setting("enabled", "false"))
    await session.flush()

    loaded = await load_runtime_settings(session)

    assert loaded == RuntimeSettings(
        model=DEFAULT_RUNTIME_SETTINGS.model,
        daily_budget_usd=DEFAULT_RUNTIME_SETTINGS.daily_budget_usd,
        enabled=False,
    )


async def test_invalid_enabled_value_keeps_the_other_stored_values(
    session: AsyncSession,
) -> None:
    session.add_all(
        [
            setting("model", "claude-sonnet-5-5"),
            setting("daily_budget_usd", "2.35"),
            setting("enabled", 0),
        ]
    )
    await session.flush()

    loaded = await load_runtime_settings(session)

    assert loaded == RuntimeSettings(
        model="claude-sonnet-5-5", daily_budget_usd=Decimal("2.35"), enabled=False
    )


async def test_other_invalid_settings_do_not_disable_the_assistant(
    session: AsyncSession,
) -> None:
    session.add_all([setting("model", "gpt-unknown"), setting("daily_budget_usd", "a lot")])
    await session.flush()

    loaded = await load_runtime_settings(session)

    assert loaded.enabled is True


async def test_stored_true_keeps_the_assistant_enabled(session: AsyncSession) -> None:
    session.add(setting("enabled", True))
    await session.flush()

    assert (await load_runtime_settings(session)).enabled is True


# spent_today_usd


async def test_spent_today_is_zero_when_there_are_no_requests(session: AsyncSession) -> None:
    spent = await spent_today_usd(session, now=NOW)

    assert spent == Decimal(0)
    assert isinstance(spent, Decimal)


async def test_spent_today_sums_todays_costs_exactly(session: AsyncSession) -> None:
    await add_request(session, created_at=NOW - timedelta(hours=1), cost=Decimal("0.00000001"))
    await add_request(session, created_at=NOW - timedelta(hours=2), cost=Decimal("0.12345678"))
    await add_request(session, created_at=NOW - timedelta(minutes=5), cost=Decimal("1.5"))

    spent = await spent_today_usd(session, now=NOW)

    assert spent == Decimal("1.62345679")
    assert isinstance(spent, Decimal)


async def test_spent_today_excludes_requests_from_one_second_before_midnight(
    session: AsyncSession,
) -> None:
    await add_request(session, created_at=MIDNIGHT - timedelta(seconds=1), cost=Decimal("0.5"))
    await add_request(session, created_at=NOW - timedelta(hours=1), cost=Decimal("0.25"))

    spent = await spent_today_usd(session, now=NOW)

    assert spent == Decimal("0.25")


async def test_spent_today_includes_requests_at_exactly_midnight(session: AsyncSession) -> None:
    await add_request(session, created_at=MIDNIGHT, cost=Decimal("0.5"))

    spent = await spent_today_usd(session, now=NOW)

    assert spent == Decimal("0.5")


async def test_spent_today_counts_only_the_public_chat(session: AsyncSession) -> None:
    # Evals have their own cost cap per run: they must not use up the visitors' budget
    await add_request(session, created_at=NOW - timedelta(hours=1), cost=Decimal("0.25"))
    await add_request(
        session,
        created_at=NOW - timedelta(hours=1),
        cost=Decimal("0.5"),
        origin=RequestOrigin.EVAL_ANSWER,
    )
    await add_request(
        session,
        created_at=NOW - timedelta(hours=1),
        cost=Decimal("2"),
        origin=RequestOrigin.EVAL_JUDGE,
    )

    spent = await spent_today_usd(session, now=NOW)

    assert spent == Decimal("0.25")


async def test_spent_today_ignores_earlier_days(session: AsyncSession) -> None:
    await add_request(session, created_at=NOW - timedelta(days=1), cost=Decimal("0.75"))
    await add_request(session, created_at=NOW - timedelta(days=30), cost=Decimal("3"))

    spent = await spent_today_usd(session, now=NOW)

    assert spent == Decimal(0)


async def test_spent_today_counts_midnight_in_utc_not_in_another_time_zone(
    session: AsyncSession,
) -> None:
    # 23:30 UTC the day before is already "today" in Warsaw, but not in UTC
    await add_request(session, created_at=MIDNIGHT - timedelta(minutes=30), cost=Decimal("0.5"))

    spent = await spent_today_usd(session, now=NOW)

    assert spent == Decimal(0)


async def test_spent_today_rejects_a_naive_datetime(session: AsyncSession) -> None:
    naive = datetime(2031, 3, 10, 14, 30)  # deliberately without a time zone

    with pytest.raises(ValueError):
        await spent_today_usd(session, now=naive)


# check_budget


async def test_check_budget_passes_with_no_spending_and_a_sufficient_budget(
    session: AsyncSession,
) -> None:
    await check_budget(session, REQUEST, settings("1.00"), now=NOW)


async def test_check_budget_passes_when_spent_plus_estimate_equals_the_budget(
    session: AsyncSession,
) -> None:
    spent = Decimal("0.40000000")
    await add_request(session, created_at=NOW - timedelta(hours=1), cost=spent)
    budget = spent + estimate_max_cost_usd(REQUEST)

    await check_budget(
        session,
        REQUEST,
        RuntimeSettings(model=DEFAULT_MODEL, daily_budget_usd=budget, enabled=True),
        now=NOW,
    )


async def test_check_budget_blocks_when_spent_plus_estimate_is_just_above_the_budget(
    session: AsyncSession,
) -> None:
    spent = Decimal("0.40000000")
    await add_request(session, created_at=NOW - timedelta(hours=1), cost=spent)
    budget = spent + estimate_max_cost_usd(REQUEST) - Decimal("0.00000001")

    with pytest.raises(BudgetExceededError):
        await check_budget(
            session,
            REQUEST,
            RuntimeSettings(model=DEFAULT_MODEL, daily_budget_usd=budget, enabled=True),
            now=NOW,
        )


async def test_check_budget_blocks_when_today_already_spent_the_budget(
    session: AsyncSession,
) -> None:
    await add_request(session, created_at=NOW - timedelta(hours=1), cost=Decimal("1.00"))

    with pytest.raises(BudgetExceededError):
        await check_budget(session, REQUEST, settings("1.00"), now=NOW)


async def test_check_budget_ignores_yesterdays_spending(session: AsyncSession) -> None:
    await add_request(session, created_at=MIDNIGHT - timedelta(seconds=1), cost=Decimal("5.00"))

    await check_budget(session, REQUEST, settings("1.00"), now=NOW)


async def test_zero_budget_blocks_every_request(session: AsyncSession) -> None:
    with pytest.raises(BudgetExceededError):
        await check_budget(session, REQUEST, settings("0"), now=NOW)


async def test_budget_exceeded_error_has_its_code(session: AsyncSession) -> None:
    with pytest.raises(BudgetExceededError) as raised:
        await check_budget(session, REQUEST, settings("0"), now=NOW)

    assert raised.value.code == "budget_exceeded"
