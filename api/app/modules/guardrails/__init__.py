"""Guardrails: what stops a request before it costs money (kill switch, length, daily budget)."""

from app.modules.guardrails.checks import (
    MAX_QUESTION_CHARS,
    AssistantDisabledError,
    BudgetExceededError,
    EmptyQuestionError,
    GuardrailError,
    QuestionTooLongError,
    check_budget,
    check_question,
    spent_today_usd,
)
from app.modules.guardrails.settings import (
    DEFAULT_RUNTIME_SETTINGS,
    MAX_DAILY_BUDGET_USD,
    SETTINGS,
    AppSettingsRecord,
    InvalidSettingsError,
    RuntimeSettings,
    Setting,
    load_runtime_settings,
    prepare_update,
    save_settings,
)
from app.modules.llm import estimate_max_cost_usd  # re-exported: guardrails use it

__all__ = [
    "DEFAULT_RUNTIME_SETTINGS",
    "MAX_DAILY_BUDGET_USD",
    "MAX_QUESTION_CHARS",
    "SETTINGS",
    "AppSettingsRecord",
    "AssistantDisabledError",
    "BudgetExceededError",
    "EmptyQuestionError",
    "GuardrailError",
    "InvalidSettingsError",
    "QuestionTooLongError",
    "RuntimeSettings",
    "Setting",
    "check_budget",
    "check_question",
    "estimate_max_cost_usd",
    "load_runtime_settings",
    "prepare_update",
    "save_settings",
    "spent_today_usd",
]
