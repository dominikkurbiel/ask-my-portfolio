"""Checks that run before the model is called: each one can stop a request that would cost money."""

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.guardrails.settings import RuntimeSettings
from app.modules.llm import LLMRequest, estimate_max_cost_usd
from app.modules.telemetry import LLMRequestRecord, RequestOrigin

MAX_QUESTION_CHARS = 500


class GuardrailError(Exception):
    """A request was stopped on purpose. `code` tells the interface which message to show."""

    code: str = "guardrail"


class AssistantDisabledError(GuardrailError):
    code = "assistant_disabled"


class EmptyQuestionError(GuardrailError):
    code = "empty_question"


class QuestionTooLongError(GuardrailError):
    code = "question_too_long"


class BudgetExceededError(GuardrailError):
    code = "budget_exceeded"


def check_question(question: str, settings: RuntimeSettings) -> None:
    """Cheap checks that need no database: run them before retrieval."""
    if not settings.enabled:
        raise AssistantDisabledError
    if not question.strip():
        raise EmptyQuestionError
    if len(question.strip()) > MAX_QUESTION_CHARS:
        raise QuestionTooLongError


async def spent_today_usd(session: AsyncSession, *, now: datetime) -> Decimal:
    """What the public chat's model calls cost since midnight UTC of `now`.

    Eval calls don't count: an eval run has its own cost cap, and must neither use up the
    visitors' budget nor be blocked by a busy day.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    midnight = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    total = await session.scalar(
        select(func.coalesce(func.sum(LLMRequestRecord.cost_usd), 0)).where(
            LLMRequestRecord.created_at >= midnight,
            LLMRequestRecord.origin == RequestOrigin.CHAT,
        )
    )
    return Decimal(total or 0)


async def check_budget(
    session: AsyncSession, request: LLMRequest, settings: RuntimeSettings, *, now: datetime
) -> None:
    """Stop the request if, even at its worst, it could take today's spending over the budget.

    Known race: a request's cost is recorded only when its stream ends, so every request still
    streaming is invisible here and concurrent requests all pass against the same total. The
    overshoot grows with the number of parallel requests (about $0.0012 each on Haiku). Before
    the public launch (stage 9) this becomes a reservation taken under a database lock; until
    then the spend limit in the Anthropic console is the hard ceiling.
    """
    spent = await spent_today_usd(session, now=now)
    if spent + estimate_max_cost_usd(request) > settings.daily_budget_usd:
        raise BudgetExceededError
