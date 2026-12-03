"""Guardrails without a database: error codes, defaults, question checks and the cost ceiling."""

from dataclasses import fields, replace
from decimal import Decimal
from math import ceil

import pytest

import app.modules.guardrails as guardrails
import app.modules.llm as llm
from app.modules.guardrails import (
    DEFAULT_RUNTIME_SETTINGS,
    MAX_QUESTION_CHARS,
    SETTINGS,
    AssistantDisabledError,
    BudgetExceededError,
    GuardrailError,
    QuestionTooLongError,
    RuntimeSettings,
    Setting,
    check_question,
    estimate_max_cost_usd,
)
from app.modules.llm import DEFAULT_MODEL, LLMRequest, SourceDocument, Usage, cost_usd

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"

ENABLED = RuntimeSettings(model=DEFAULT_MODEL, daily_budget_usd=Decimal("1.00"), enabled=True)
DISABLED = replace(ENABLED, enabled=False)


def request(
    *,
    model: str = HAIKU,
    system: str = "abcd",
    documents: tuple[SourceDocument, ...] = (SourceDocument("chunk:1", "ab", "abcdef"),),
    question: str = "abc",
    max_tokens: int = 100,
) -> LLMRequest:
    return LLMRequest(
        model=model,
        system=system,
        documents=documents,
        question=question,
        max_tokens=max_tokens,
    )


def prompt_chars(req: LLMRequest) -> int:
    return (
        len(req.system)
        + sum(len(document.title) + len(document.text) for document in req.documents)
        + len(req.question)
    )


# Errors


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (AssistantDisabledError, "assistant_disabled"),
        (QuestionTooLongError, "question_too_long"),
        (BudgetExceededError, "budget_exceeded"),
    ],
)
def test_each_guardrail_error_has_its_machine_readable_code(
    error: type[GuardrailError], code: str
) -> None:
    assert error.code == code


@pytest.mark.parametrize(
    "error", [AssistantDisabledError, QuestionTooLongError, BudgetExceededError]
)
def test_each_guardrail_error_is_a_guardrail_error(error: type[Exception]) -> None:
    assert issubclass(error, GuardrailError)


def test_guardrail_error_is_an_exception() -> None:
    assert issubclass(GuardrailError, Exception)


# Defaults


def test_default_runtime_settings_use_the_default_model() -> None:
    assert DEFAULT_RUNTIME_SETTINGS.model == DEFAULT_MODEL == HAIKU


def test_default_runtime_settings_have_a_one_dollar_daily_budget() -> None:
    assert DEFAULT_RUNTIME_SETTINGS.daily_budget_usd == Decimal("1.00")
    assert isinstance(DEFAULT_RUNTIME_SETTINGS.daily_budget_usd, Decimal)


def test_default_runtime_settings_are_enabled() -> None:
    assert DEFAULT_RUNTIME_SETTINGS.enabled is True


def test_runtime_settings_are_immutable() -> None:
    settings = RuntimeSettings(model=HAIKU, daily_budget_usd=Decimal("1.00"), enabled=True)

    with pytest.raises(AttributeError):
        settings.enabled = False  # pyright: ignore[reportAttributeAccessIssue]


def test_max_question_chars_is_500() -> None:
    assert MAX_QUESTION_CHARS == 500


# check_question


def test_normal_question_passes() -> None:
    check_question("Did she build a billing service?", ENABLED)


def test_disabled_assistant_rejects_a_normal_question() -> None:
    with pytest.raises(AssistantDisabledError):
        check_question("Did she build a billing service?", DISABLED)


def test_disabled_is_checked_before_length() -> None:
    too_long = "a" * (MAX_QUESTION_CHARS + 1)

    with pytest.raises(AssistantDisabledError):
        check_question(too_long, DISABLED)


def test_question_one_character_over_the_limit_is_too_long() -> None:
    question = "a" * (MAX_QUESTION_CHARS + 1)

    with pytest.raises(QuestionTooLongError):
        check_question(question, ENABLED)


def test_question_of_exactly_the_limit_passes() -> None:
    check_question("a" * MAX_QUESTION_CHARS, ENABLED)


def test_polish_characters_count_as_one_character_each() -> None:
    question = "ąćęłńóśźż" * 55 + "ą" * 5  # 500 characters, many more UTF-8 bytes

    assert len(question) == MAX_QUESTION_CHARS
    check_question(question, ENABLED)


def test_polish_question_over_the_limit_is_too_long() -> None:
    question = "ż" * (MAX_QUESTION_CHARS + 1)

    with pytest.raises(QuestionTooLongError):
        check_question(question, ENABLED)


def test_surrounding_whitespace_does_not_count_towards_the_limit() -> None:
    question = "  \n\t" + "a" * MAX_QUESTION_CHARS + " \n  "

    check_question(question, ENABLED)


def test_empty_question_error_has_its_machine_readable_code() -> None:
    assert guardrails.EmptyQuestionError.code == "empty_question"


def test_empty_question_error_is_a_guardrail_error() -> None:
    assert issubclass(guardrails.EmptyQuestionError, GuardrailError)


@pytest.mark.parametrize("question", ["", "   ", "\n\t"], ids=["empty", "spaces", "newline-tab"])
def test_empty_or_whitespace_only_question_is_rejected(question: str) -> None:
    with pytest.raises(guardrails.EmptyQuestionError):
        check_question(question, ENABLED)


def test_disabled_is_checked_before_emptiness() -> None:
    with pytest.raises(AssistantDisabledError):
        check_question("   ", DISABLED)


def test_single_character_question_is_not_empty() -> None:
    check_question(" ż ", ENABLED)


def test_inner_whitespace_counts_towards_the_limit() -> None:
    question = "a" + " " * (MAX_QUESTION_CHARS - 1) + "a"

    with pytest.raises(QuestionTooLongError):
        check_question(question, ENABLED)


# estimate_max_cost_usd


def test_estimate_matches_the_pessimistic_formula_on_a_small_request() -> None:
    req = request()  # 4 + 2 + 6 + 3 = 15 characters -> ceil(15 / 2) = 8 tokens

    estimate = estimate_max_cost_usd(req)

    assert estimate == cost_usd(
        HAIKU, Usage(input_tokens=0, output_tokens=100, cache_write_5m_input_tokens=8)
    )
    # Haiku: 8 x $0.125 + 100 x $0.50 per million tokens
    assert estimate == Decimal("0.000051")


def test_estimate_is_a_decimal() -> None:
    assert isinstance(estimate_max_cost_usd(request()), Decimal)


def test_estimate_counts_system_every_document_title_and_text_and_the_question() -> None:
    req = request(
        system="Rules for the assistant.",
        documents=(
            SourceDocument("chunk:1", "cv.md > Doświadczenie", "Zbudowała usługę płatności."),
            SourceDocument("chunk:2", "about.md > Hobbies", "Climbing and chess."),
        ),
        question="Czy lubi gęste systemy?",
        max_tokens=300,
    )
    tokens = ceil(prompt_chars(req) / 2)

    estimate = estimate_max_cost_usd(req)

    assert estimate == cost_usd(
        HAIKU, Usage(input_tokens=0, output_tokens=300, cache_write_5m_input_tokens=tokens)
    )


def test_estimate_counts_polish_characters_not_bytes() -> None:
    req = request(system="", documents=(), question="ąęłńóśźżć", max_tokens=0)  # 9 chars

    estimate = estimate_max_cost_usd(req)

    assert estimate == cost_usd(
        HAIKU, Usage(input_tokens=0, output_tokens=0, cache_write_5m_input_tokens=5)
    )


def test_estimate_of_a_request_without_documents() -> None:
    req = request(documents=())  # 4 + 3 = 7 characters -> 4 tokens

    estimate = estimate_max_cost_usd(req)

    assert estimate == cost_usd(
        HAIKU, Usage(input_tokens=0, output_tokens=100, cache_write_5m_input_tokens=4)
    )


def test_estimate_grows_with_max_tokens() -> None:
    small = estimate_max_cost_usd(request(max_tokens=100))

    large = estimate_max_cost_usd(request(max_tokens=1000))

    assert large > small


def test_estimate_grows_with_document_text() -> None:
    short = estimate_max_cost_usd(request(documents=(SourceDocument("chunk:1", "cv", "a"),)))

    long = estimate_max_cost_usd(request(documents=(SourceDocument("chunk:1", "cv", "a" * 5000),)))

    assert long > short


def test_estimate_grows_with_another_document() -> None:
    one = (SourceDocument("chunk:1", "cv", "Python"),)
    two = (*one, SourceDocument("chunk:2", "cv", "PostgreSQL"))

    assert estimate_max_cost_usd(request(documents=two)) > estimate_max_cost_usd(
        request(documents=one)
    )


def test_estimate_uses_the_prices_of_the_requested_model() -> None:
    haiku = estimate_max_cost_usd(request(model=HAIKU))

    sonnet = estimate_max_cost_usd(request(model=SONNET))

    assert sonnet > haiku
    assert sonnet == cost_usd(
        SONNET, Usage(input_tokens=0, output_tokens=100, cache_write_5m_input_tokens=8)
    )


@pytest.mark.parametrize("model", [HAIKU, SONNET])
def test_estimate_is_at_least_the_cost_of_the_prompt_billed_as_plain_input(model: str) -> None:
    req = request(
        model=model,
        system="You are the portfolio assistant of Jane Doe." * 20,
        documents=(SourceDocument("chunk:1", "cv.md > Skills", "Python, PostgreSQL. " * 50),),
        question="What does she know?",
        max_tokens=1024,
    )
    plain = cost_usd(
        model, Usage(input_tokens=ceil(prompt_chars(req) / 2), output_tokens=req.max_tokens)
    )

    estimate = estimate_max_cost_usd(req)

    assert estimate >= plain


def test_estimate_lives_in_llm_and_guardrails_re_exports_the_same_function() -> None:
    from_llm = getattr(llm, "estimate_max_cost_usd", None)

    assert from_llm is not None, "app.modules.llm must export estimate_max_cost_usd"
    assert from_llm is guardrails.estimate_max_cost_usd


def test_estimate_rejects_an_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        estimate_max_cost_usd(request(model="gpt-unknown"))


# The settings registry


def test_every_runtime_setting_has_exactly_one_definition() -> None:
    keys = [setting.key for setting in SETTINGS]

    assert sorted(keys) == sorted(field.name for field in fields(RuntimeSettings))
    assert len(keys) == len(set(keys))


def test_the_defaults_come_from_the_registry() -> None:
    assert (
        RuntimeSettings(**{setting.key: setting.default for setting in SETTINGS})
        == DEFAULT_RUNTIME_SETTINGS
    )


@pytest.mark.parametrize(
    ("key", "kind"), [("model", str), ("daily_budget_usd", Decimal), ("enabled", bool)]
)
def test_each_setting_declares_its_type(key: str, kind: type) -> None:
    (setting,) = [setting for setting in SETTINGS if setting.key == key]

    assert setting.kind is kind
    assert isinstance(setting.default, kind)


def test_enabled_setting_fails_closed_when_its_stored_value_is_invalid() -> None:
    (enabled,) = [setting for setting in SETTINGS if setting.key == "enabled"]

    assert enabled.on_invalid is False


@pytest.mark.parametrize("key", ["model", "daily_budget_usd"])
def test_other_settings_fall_back_to_their_default_when_invalid(key: str) -> None:
    (setting,) = [setting for setting in SETTINGS if setting.key == key]

    assert setting.on_invalid is None


def test_a_setting_falls_back_to_its_default_unless_declared_otherwise() -> None:
    setting = Setting(key="theme", kind=str, default="light", description="Colour theme")

    assert setting.on_invalid is None
