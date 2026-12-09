"""Validating an admin's partial update of the runtime settings, without a database."""

from collections.abc import Iterable
from decimal import Decimal
from typing import cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.guardrails import (
    DEFAULT_RUNTIME_SETTINGS,
    MAX_DAILY_BUDGET_USD,
    AppSettingsRecord,
    InvalidSettingsError,
    RuntimeSettings,
    load_runtime_settings,
    prepare_update,
)
from app.modules.llm import DEFAULT_MODEL, MODELS

OTHER_MODEL = next(model for model in MODELS if model != DEFAULT_MODEL)


class FakeSession:
    """Just enough of an AsyncSession for load_runtime_settings: scalars() returns the rows."""

    def __init__(self, records: Iterable[AppSettingsRecord]) -> None:
        self._records = list(records)

    async def scalars(self, statement: object) -> list[AppSettingsRecord]:
        return self._records


async def load(stored: dict[str, object]) -> RuntimeSettings:
    records = [AppSettingsRecord(key=key, value=value) for key, value in stored.items()]
    return await load_runtime_settings(cast(AsyncSession, FakeSession(records)))


def errors_of(changes: dict[str, object]) -> dict[str, str]:
    with pytest.raises(InvalidSettingsError) as caught:
        prepare_update(changes)
    return caught.value.errors


# The public API


def test_the_daily_budget_ceiling_is_twenty_dollars() -> None:
    assert Decimal("20") == MAX_DAILY_BUDGET_USD
    assert isinstance(MAX_DAILY_BUDGET_USD, Decimal)


def test_invalid_settings_error_is_a_value_error() -> None:
    assert issubclass(InvalidSettingsError, ValueError)


# Empty update


def test_empty_update_changes_nothing() -> None:
    assert prepare_update({}) == {}


# model


@pytest.mark.parametrize("model", list(MODELS))
def test_every_known_model_is_stored_as_its_id(model: str) -> None:
    assert prepare_update({"model": model}) == {"model": model}


@pytest.mark.parametrize(
    "model",
    ["gpt-unknown", "", "claude-żółw", None, 42, True],
    ids=["unknown-id", "empty", "polish-chars", "none", "int", "bool"],
)
def test_model_must_be_a_known_model_id(model: object) -> None:
    errors = errors_of({"model": model})

    assert list(errors) == ["model"]


def test_model_id_is_case_sensitive() -> None:
    errors = errors_of({"model": DEFAULT_MODEL.upper()})

    assert list(errors) == ["model"]


# daily_budget_usd


@pytest.mark.parametrize(
    ("budget", "stored"),
    [
        (Decimal("2.50"), "2.50"),
        ("2.50", "2.50"),
        ("3", "3"),
        (Decimal("0.01"), "0.01"),
    ],
    ids=["decimal", "decimal-string", "whole-string", "one-cent"],
)
def test_budget_is_stored_as_an_exact_decimal_string(budget: object, stored: str) -> None:
    prepared = prepare_update({"daily_budget_usd": budget})

    assert prepared == {"daily_budget_usd": stored}
    assert isinstance(prepared["daily_budget_usd"], str)


@pytest.mark.parametrize("budget", [Decimal("0"), "0", "0.00"], ids=["decimal", "str", "str-cents"])
def test_zero_budget_is_allowed_because_it_pauses_spending(budget: object) -> None:
    prepared = prepare_update({"daily_budget_usd": budget})

    assert Decimal(cast(str, prepared["daily_budget_usd"])) == 0


@pytest.mark.parametrize("budget", [MAX_DAILY_BUDGET_USD, "20", "20.00"])
def test_budget_of_exactly_the_ceiling_is_allowed(budget: object) -> None:
    prepared = prepare_update({"daily_budget_usd": budget})

    assert Decimal(cast(str, prepared["daily_budget_usd"])) == MAX_DAILY_BUDGET_USD


@pytest.mark.parametrize(
    "budget",
    [Decimal("20.01"), "20.01", "1000", MAX_DAILY_BUDGET_USD + Decimal("0.000001")],
    ids=["cent-over-decimal", "cent-over-str", "typo-1000", "fraction-of-a-cent-over"],
)
def test_budget_above_the_ceiling_is_rejected(budget: object) -> None:
    errors = errors_of({"daily_budget_usd": budget})

    assert list(errors) == ["daily_budget_usd"]


@pytest.mark.parametrize("budget", [Decimal("-0.01"), "-1"], ids=["decimal", "str"])
def test_negative_budget_is_rejected(budget: object) -> None:
    errors = errors_of({"daily_budget_usd": budget})

    assert list(errors) == ["daily_budget_usd"]


@pytest.mark.parametrize(
    "budget",
    [2.5, 0.0, True, False, 3, 0, None],
    ids=["float", "zero-float", "true", "false", "int", "zero-int", "none"],
)
def test_budget_must_be_a_decimal_or_a_string(budget: object) -> None:
    errors = errors_of({"daily_budget_usd": budget})

    assert list(errors) == ["daily_budget_usd"]


@pytest.mark.parametrize(
    "budget",
    ["NaN", "Infinity", "-Infinity", Decimal("NaN"), Decimal("Infinity")],
    ids=["nan-str", "inf-str", "minus-inf-str", "nan-decimal", "inf-decimal"],
)
def test_non_finite_budget_is_rejected(budget: object) -> None:
    errors = errors_of({"daily_budget_usd": budget})

    assert list(errors) == ["daily_budget_usd"]


@pytest.mark.parametrize(
    "budget",
    ["1e1", "1E+1", "0.001", Decimal("0.001"), "-0", " 2.50", "2.", ".5"],
    ids=[
        "exponent",
        "exponent-upper",
        "fraction-of-a-cent",
        "fraction-of-a-cent-decimal",
        "minus-zero",
        "padded",
        "trailing-dot",
        "leading-dot",
    ],
)
def test_budget_must_be_written_in_dollars_and_cents(budget: object) -> None:
    # Stored as written, so the admin form can show it back and compare it unchanged
    errors = errors_of({"daily_budget_usd": budget})

    assert list(errors) == ["daily_budget_usd"]


@pytest.mark.parametrize(
    "budget",
    ["", "abc", "2,50", "dwa złote", "$2"],
    ids=["empty", "letters", "comma-decimal", "polish-words", "dollar-sign"],
)
def test_non_numeric_budget_string_is_rejected(budget: str) -> None:
    errors = errors_of({"daily_budget_usd": budget})

    assert list(errors) == ["daily_budget_usd"]


# enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_enabled_is_stored_as_a_bool(enabled: bool) -> None:
    prepared = prepare_update({"enabled": enabled})

    assert prepared == {"enabled": enabled}
    assert prepared["enabled"] is enabled


@pytest.mark.parametrize(
    "enabled",
    ["true", "false", 1, 0, None],
    ids=["str-true", "str-false", "int-one", "int-zero", "none"],
)
def test_enabled_must_be_a_real_bool(enabled: object) -> None:
    errors = errors_of({"enabled": enabled})

    assert list(errors) == ["enabled"]


# Unknown keys


@pytest.mark.parametrize("key", ["theme", "", "język", "Model"])
def test_a_key_outside_the_registry_is_rejected(key: str) -> None:
    errors = errors_of({key: "anything"})

    assert list(errors) == [key]


# Several changes at once


def test_valid_changes_to_every_setting_are_prepared_together() -> None:
    prepared = prepare_update(
        {"model": OTHER_MODEL, "daily_budget_usd": Decimal("5.00"), "enabled": False}
    )

    assert prepared == {"model": OTHER_MODEL, "daily_budget_usd": "5.00", "enabled": False}


def test_all_problems_are_reported_together() -> None:
    errors = errors_of(
        {"model": "gpt-unknown", "daily_budget_usd": "1000", "enabled": "yes", "theme": "dark"}
    )

    assert set(errors) == {"model", "daily_budget_usd", "enabled", "theme"}


def test_each_error_is_a_short_human_readable_message() -> None:
    errors = errors_of({"model": "gpt-unknown", "daily_budget_usd": 2.5})

    for message in errors.values():
        assert isinstance(message, str)
        assert message.strip()
        assert len(message) <= 200


def test_one_invalid_key_rejects_the_whole_update() -> None:
    errors = errors_of({"model": OTHER_MODEL, "daily_budget_usd": "-1", "enabled": False})

    assert list(errors) == ["daily_budget_usd"]


# Round trip through the loader


async def test_prepared_model_loads_back_as_the_model_that_was_set() -> None:
    settings = await load(prepare_update({"model": OTHER_MODEL}))

    assert settings.model == OTHER_MODEL


@pytest.mark.parametrize(
    "budget", [Decimal("2.50"), "3", Decimal("0"), MAX_DAILY_BUDGET_USD, "0.01"]
)
async def test_prepared_budget_loads_back_as_the_amount_that_was_set(budget: object) -> None:
    settings = await load(prepare_update({"daily_budget_usd": budget}))

    assert settings.daily_budget_usd == Decimal(str(budget))
    assert isinstance(settings.daily_budget_usd, Decimal)


@pytest.mark.parametrize("enabled", [True, False])
async def test_prepared_kill_switch_loads_back_as_the_value_that_was_set(enabled: bool) -> None:
    settings = await load(prepare_update({"enabled": enabled}))

    assert settings.enabled is enabled


async def test_a_full_prepared_update_loads_back_unchanged() -> None:
    changes: dict[str, object] = {
        "model": OTHER_MODEL,
        "daily_budget_usd": Decimal("7.25"),
        "enabled": False,
    }

    settings = await load(prepare_update(changes))

    assert settings == RuntimeSettings(
        model=OTHER_MODEL, daily_budget_usd=Decimal("7.25"), enabled=False
    )


# The loader respects the ceiling too


@pytest.mark.parametrize("stored", ["50", "20.01", "1000"])
async def test_stored_budget_above_the_ceiling_falls_back_to_the_default(stored: str) -> None:
    settings = await load({"daily_budget_usd": stored})

    assert settings.daily_budget_usd == DEFAULT_RUNTIME_SETTINGS.daily_budget_usd


async def test_stored_budget_of_exactly_the_ceiling_is_loaded() -> None:
    settings = await load({"daily_budget_usd": "20"})

    assert settings.daily_budget_usd == MAX_DAILY_BUDGET_USD
