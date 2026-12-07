"""The settings of one answer-eval run and choosing which cases it runs."""

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.modules.evals import CaseLanguage, Category, EvalCase
from app.modules.evals.config import EvalConfig, EvalConfigError, select_cases

DATASET = Path("evals/answers.yaml")


def make_config(**overrides: object) -> EvalConfig:
    # model_validate takes the raw input a CLI flag or form would give, not typed arguments
    return EvalConfig.model_validate({"dataset": DATASET, **overrides})


def case(case_id: str) -> EvalCase:
    return EvalCase(
        id=case_id,
        question=f"Question {case_id}?",
        category=Category.FACT,
        language=CaseLanguage.EN,
        facts=("built a billing service at Acme Payments",),
    )


CASES = (case("payments-en"), case("python-pl"), case("experience-en"))


# --- EvalConfig ----------------------------------------------------------------------------------


def test_defaults_when_only_the_dataset_is_given() -> None:
    config = EvalConfig(dataset=DATASET)

    assert config.dataset == DATASET
    assert config.answer_model == "claude-haiku-5-5"
    assert config.answer_effort is None
    assert config.judge_model == "claude-sonnet-5-5"
    assert config.judge_effort == "low"
    assert config.use_batch is True
    assert config.reuse_verdicts is True
    assert config.reps == 1
    assert config.max_cost_usd == Decimal("2")
    assert config.only == ()


def test_dataset_is_required() -> None:
    with pytest.raises(ValidationError):
        EvalConfig.model_validate({})


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"])
def test_accepts_any_registered_model_for_answers_and_judging(model: str) -> None:
    config = make_config(answer_model=model, judge_model=model)

    assert (config.answer_model, config.judge_model) == (model, model)


@pytest.mark.parametrize("field", ["answer_model", "judge_model"])
def test_rejects_a_model_missing_from_the_registry(field: str) -> None:
    with pytest.raises(ValidationError):
        make_config(**{field: "gpt-4o"})


@pytest.mark.parametrize("effort", ["low", "medium", "high", "max"])
def test_accepts_every_effort_level(effort: str) -> None:
    config = make_config(answer_effort=effort, judge_effort=effort)

    assert (config.answer_effort, config.judge_effort) == (effort, effort)


@pytest.mark.parametrize("field", ["answer_effort", "judge_effort"])
def test_rejects_an_unknown_effort_level(field: str) -> None:
    with pytest.raises(ValidationError):
        make_config(**{field: "extreme"})


@pytest.mark.parametrize("field", ["use_batch", "reuse_verdicts"])
@pytest.mark.parametrize("value", ["no", 0])
def test_flags_accept_only_real_booleans(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_config(**{field: value})


@pytest.mark.parametrize("reps", [1, 5])
def test_accepts_reps_from_one_to_five(reps: int) -> None:
    assert make_config(reps=reps).reps == reps


@pytest.mark.parametrize("reps", [0, 6])
def test_rejects_reps_outside_one_to_five(reps: int) -> None:
    with pytest.raises(ValidationError):
        make_config(reps=reps)


@pytest.mark.parametrize("cap", [Decimal("0.01"), Decimal("10")])
def test_accepts_a_cost_cap_above_zero_up_to_ten_dollars(cap: Decimal) -> None:
    assert make_config(max_cost_usd=cap).max_cost_usd == cap


def test_accepts_the_cost_cap_as_text_from_a_cli_flag() -> None:
    config = make_config(max_cost_usd="1.50")

    assert config.max_cost_usd == Decimal("1.50")


@pytest.mark.parametrize("cap", [Decimal("0"), Decimal("-1"), Decimal("10.01"), Decimal("100")])
def test_rejects_a_cost_cap_of_zero_or_above_ten_dollars(cap: Decimal) -> None:
    with pytest.raises(ValidationError):
        make_config(max_cost_usd=cap)


def test_keeps_the_ids_of_the_cases_to_run() -> None:
    config = make_config(only=("payments-en", "python-pl"))

    assert config.only == ("payments-en", "python-pl")


def test_rejects_an_unknown_field() -> None:
    with pytest.raises(ValidationError):
        make_config(max_cost=Decimal("1"))


def test_is_immutable() -> None:
    config = make_config()

    with pytest.raises(ValidationError):
        config.reps = 2  # pyright: ignore[reportAttributeAccessIssue]


# --- select_cases ---------------------------------------------------------------------------------


def test_selects_all_cases_in_dataset_order_when_only_is_empty() -> None:
    selected = select_cases(CASES, ())

    assert selected == CASES


def test_selects_the_listed_cases_in_dataset_order() -> None:
    selected = select_cases(CASES, ["experience-en", "payments-en"])

    assert [c.id for c in selected] == ["payments-en", "experience-en"]


def test_a_duplicated_id_selects_its_case_once() -> None:
    selected = select_cases(CASES, ["python-pl", "python-pl"])

    assert [c.id for c in selected] == ["python-pl"]


def test_an_unknown_id_names_every_unknown_id_in_the_error() -> None:
    with pytest.raises(EvalConfigError) as error:
        select_cases(CASES, ["payments-en", "salary-en", "zażółć-pl"])

    assert "salary-en" in str(error.value)
    assert "zażółć-pl" in str(error.value)


def test_eval_config_error_is_a_value_error() -> None:
    assert issubclass(EvalConfigError, ValueError)
