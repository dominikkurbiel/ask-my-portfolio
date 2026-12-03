"""Checks that run before the model is called: each one can stop a request that would cost money."""

import math
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.guardrails.settings import RuntimeSettings
from app.modules.llm import LLMRequest, Usage, cost_usd
from app.modules.telemetry import LLMRequestRecord

MAX_QUESTION_CHARS = 500


class GuardrailError(Exception):
    """A request was stopped on purpose. `code` tells the interface which message to show."""

    code: str = "guardrail"


class AssistantDisabledError(GuardrailError):
    code = "assistant_disabled"


class QuestionTooLongError(GuardrailError):
    code = "question_too_long"


class BudgetExceededError(GuardrailError):
    code = "budget_exceeded"


def check_question(question: str, settings: RuntimeSettings) -> None:
    """Cheap checks that need no database: run them before retrieval."""
    if not settings.enabled:
        raise AssistantDisabledError
    if len(question.strip()) > MAX_QUESTION_CHARS:
        raise QuestionTooLongError


def estimate_max_cost_usd(request: LLMRequest) -> Decimal:
    """A pessimistic ceiling for the cost of `request`, known before the call.

    The exact token count is only known afterwards, so: about one token per two characters
    (real text averages more characters per token), every prompt token at the cache write price
    (dearer than plain input) and the full max_tokens of output.
    """
    chars = (
        len(request.system)
        + sum(len(document.title) + len(document.text) for document in request.documents)
        + len(request.question)
    )
    ceiling = Usage(
        input_tokens=0,
        output_tokens=request.max_tokens,
        cache_write_5m_input_tokens=math.ceil(chars / 2),
    )
    return cost_usd(request.model, ceiling)


async def spent_today_usd(session: AsyncSession, *, now: datetime) -> Decimal:
    """What the model calls cost since midnight UTC of `now`."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    midnight = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    total = await session.scalar(
        select(func.coalesce(func.sum(LLMRequestRecord.cost_usd), 0)).where(
            LLMRequestRecord.created_at >= midnight
        )
    )
    return Decimal(total or 0)


async def check_budget(
    session: AsyncSession, request: LLMRequest, settings: RuntimeSettings, *, now: datetime
) -> None:
    """Stop the request if, even at its worst, it could take today's spending over the budget.

    Two requests at the same instant can both pass (a race); the overshoot is at most one
    request's cost, and the spend limit in the Anthropic console is the hard ceiling.
    """
    spent = await spent_today_usd(session, now=now)
    if spent + estimate_max_cost_usd(request) > settings.daily_budget_usd:
        raise BudgetExceededError
