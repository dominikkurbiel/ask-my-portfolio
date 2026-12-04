"""Pessimistic cost ceilings of an eval run, checked before anything is paid, and its budget."""

from decimal import Decimal
from pathlib import Path

import pytest

from app.modules.answering import DEFAULT_MAX_TOKENS
from app.modules.evals.config import EvalConfig
from app.modules.evals.costs import (
    ANSWER_INPUT_TOKENS_CEILING,
    JUDGE_INPUT_TOKENS_CEILING,
    JUDGE_MAX_TOKENS,
    CostCapError,
    RunBudget,
    answer_ceiling_usd,
    check_affordable,
    judge_ceiling_usd,
    run_ceiling_usd,
)
from app.modules.llm.costs import Usage, cost_usd
from app.modules.llm.registry import MODELS

MODEL_IDS = sorted(MODELS)
DATASET_SIZE = 31


def make_config(**overrides: object) -> EvalConfig:
    return EvalConfig.model_validate({"dataset": Path("evals/answers.yaml"), **overrides})


def per_case_usd(config: EvalConfig) -> Decimal:
    return answer_ceiling_usd(config.answer_model) + judge_ceiling_usd(
        config.judge_model, batch=config.use_batch
    )


# --- Ceilings -------------------------------------------------------------------------------------


def test_token_ceilings_have_the_documented_values() -> None:
    assert (ANSWER_INPUT_TOKENS_CEILING, JUDGE_INPUT_TOKENS_CEILING, JUDGE_MAX_TOKENS) == (
        8000,
        10000,
        4096,
    )


@pytest.mark.parametrize("model", MODEL_IDS)
def test_answer_ceiling_prices_all_input_as_cache_writes_and_full_max_tokens(model: str) -> None:
    expected = cost_usd(
        model,
        Usage(
            input_tokens=0,
            output_tokens=DEFAULT_MAX_TOKENS,
            cache_write_5m_input_tokens=ANSWER_INPUT_TOKENS_CEILING,
        ),
    )

    assert answer_ceiling_usd(model) == expected


@pytest.mark.parametrize("model", MODEL_IDS)
@pytest.mark.parametrize("batch", [True, False])
def test_judge_ceiling_prices_full_input_and_full_max_tokens(model: str, batch: bool) -> None:
    expected = cost_usd(
        model,
        Usage(input_tokens=JUDGE_INPUT_TOKENS_CEILING, output_tokens=JUDGE_MAX_TOKENS),
        batch=batch,
    )

    assert judge_ceiling_usd(model, batch=batch) == expected


@pytest.mark.parametrize("model", MODEL_IDS)
def test_judge_ceiling_in_a_batch_is_half_the_direct_price(model: str) -> None:
    direct = judge_ceiling_usd(model, batch=False)

    assert judge_ceiling_usd(model, batch=True) == direct / 2


def test_run_ceiling_is_cases_times_one_answer_and_one_judgement() -> None:
    config = make_config()

    assert run_ceiling_usd(config, 7) == 7 * per_case_usd(config)


def test_run_ceiling_multiplies_by_reps() -> None:
    single = make_config(reps=1)
    triple = make_config(reps=3)

    assert run_ceiling_usd(triple, 7) == 3 * run_ceiling_usd(single, 7)


def test_run_ceiling_of_zero_cases_is_zero() -> None:
    assert run_ceiling_usd(make_config(reps=5), 0) == 0


def test_run_ceiling_follows_the_judge_batch_setting() -> None:
    config = make_config(use_batch=False)

    assert run_ceiling_usd(config, 3) == 3 * (
        answer_ceiling_usd("claude-haiku-5-5") + judge_ceiling_usd("claude-sonnet-5-5", batch=False)
    )


def test_the_whole_dataset_fits_the_default_cap_with_the_default_config() -> None:
    config = make_config()

    assert run_ceiling_usd(config, DATASET_SIZE) <= config.max_cost_usd


def test_the_whole_dataset_answered_by_opus_does_not_fit_the_default_cap() -> None:
    config = make_config(answer_model="claude-opus-5-5")

    assert run_ceiling_usd(config, DATASET_SIZE) > config.max_cost_usd


# --- check_affordable -----------------------------------------------------------------------------


def test_check_affordable_returns_the_ceiling_under_the_cap() -> None:
    config = make_config()

    assert check_affordable(config, 3) == run_ceiling_usd(config, 3)


def test_check_affordable_allows_a_ceiling_equal_to_the_cap() -> None:
    cap = run_ceiling_usd(make_config(), 4)
    config = make_config(max_cost_usd=cap)

    assert check_affordable(config, 4) == cap


def test_check_affordable_refuses_a_ceiling_over_the_cap() -> None:
    config = make_config(answer_model="claude-opus-5-5", reps=5, max_cost_usd=Decimal("0.50"))
    estimate = run_ceiling_usd(config, DATASET_SIZE)

    with pytest.raises(CostCapError) as error:
        check_affordable(config, DATASET_SIZE)

    assert error.value.estimate_usd == estimate
    assert error.value.cap_usd == Decimal("0.50")


def test_cost_cap_error_message_names_the_estimate_and_the_cap() -> None:
    config = make_config(max_cost_usd=Decimal("0.01"))
    estimate = run_ceiling_usd(config, DATASET_SIZE)

    with pytest.raises(CostCapError) as error:
        check_affordable(config, DATASET_SIZE)

    message = str(error.value)
    assert "0.01" in message
    assert str(estimate.quantize(Decimal("0.01"))) in message or str(estimate) in message


def test_cost_cap_error_is_a_value_error() -> None:
    assert issubclass(CostCapError, ValueError)


# --- RunBudget ------------------------------------------------------------------------------------


def test_budget_starts_with_nothing_spent() -> None:
    budget = RunBudget(Decimal("2"))

    assert budget.spent_usd == 0
    assert budget.remaining_usd == Decimal("2")


def test_budget_adds_up_actual_costs() -> None:
    budget = RunBudget(Decimal("2"))

    budget.add(Decimal("0.25"))
    budget.add(Decimal("0.50"))

    assert budget.spent_usd == Decimal("0.75")
    assert budget.remaining_usd == Decimal("1.25")


def test_budget_accepts_a_zero_cost() -> None:
    budget = RunBudget(Decimal("2"))

    budget.add(Decimal("0"))

    assert budget.spent_usd == 0


def test_budget_rejects_a_negative_cost() -> None:
    budget = RunBudget(Decimal("2"))

    with pytest.raises(ValueError):
        budget.add(Decimal("-0.01"))


@pytest.mark.parametrize(
    ("amount", "affordable"),
    [(Decimal("0.50"), True), (Decimal("1.00"), True), (Decimal("1.01"), False)],
)
def test_budget_can_afford_up_to_exactly_the_remaining_amount(
    amount: Decimal, affordable: bool
) -> None:
    budget = RunBudget(Decimal("2"))
    budget.add(Decimal("1"))

    assert budget.can_afford(amount) is affordable


def test_budget_records_an_overshoot_and_goes_negative() -> None:
    budget = RunBudget(Decimal("1"))

    budget.add(Decimal("1.30"))

    assert budget.spent_usd == Decimal("1.30")
    assert budget.remaining_usd == Decimal("-0.30")
    assert budget.can_afford(Decimal("0")) is False
