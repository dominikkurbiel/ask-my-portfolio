"""What the dashboard shows: today's budget, traffic, daily costs and the latest items to review.

The queries live here; the rules (day windows, gap filling, budget levels) are pure functions in
`costs.py`. `now` is a parameter, never read from the clock here, so tests choose the day.
"""

import uuid
from datetime import date, datetime, timedelta
from decimal import Decimal

from pydantic import BaseModel
from sqlalchemy import Date, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.admin.conversations import (
    PREVIEW_CHARS,
    ConversationSummary,
    list_conversations,
)
from app.modules.admin.costs import (
    BudgetLevel,
    budget_level,
    budget_share,
    fill_daily_costs,
    window_start,
)
from app.modules.conversations import ConversationRecord
from app.modules.feedback import AnswerFeedbackRecord, Rating
from app.modules.guardrails import load_runtime_settings, spent_today_usd
from app.modules.telemetry import LLMRequestRecord, RequestOrigin, RequestStatus

DEFAULT_DAYS = 30
MAX_DAYS = 90
RECENT_ITEMS = 5


class BudgetStatus(BaseModel):
    """The public chat's spending today (UTC) against the daily budget."""

    spent_today_usd: Decimal
    daily_budget_usd: Decimal
    # spent / budget, not capped (1.5 is 150%); null when the budget is 0
    share: Decimal | None
    level: BudgetLevel
    enabled: bool
    model: str


class Traffic(BaseModel):
    """Visitors' activity in the window."""

    conversations: int
    questions: int
    negative_feedback: int
    # Of answered questions; null when there were none
    median_duration_ms: int | None


class DailyCostEntry(BaseModel):
    day: date
    chat_usd: Decimal
    eval_answer_usd: Decimal
    eval_judge_usd: Decimal


class NegativeFeedback(BaseModel):
    """An answer a visitor rated 👎."""

    answer_id: uuid.UUID
    # Null for answers given outside a conversation (older rows)
    conversation_id: uuid.UUID | None
    question: str
    rated_at: datetime


class Dashboard(BaseModel):
    days: int
    # Midnight UTC of the window's first day; traffic and daily costs start here
    since: datetime
    budget: BudgetStatus
    traffic: Traffic
    # One entry per day, oldest first, days without spending included
    daily_costs: list[DailyCostEntry]
    recent_conversations: list[ConversationSummary]
    recent_negative_feedback: list[NegativeFeedback]


async def load_dashboard(session: AsyncSession, *, now: datetime, days: int) -> Dashboard:
    since = window_start(now, days)
    until = since + timedelta(days=days)  # midnight after today: the window's end
    return Dashboard(
        days=days,
        since=since,
        budget=await _budget(session, now),
        traffic=await _traffic(session, since, until),
        daily_costs=await _daily_costs(session, since, until, days=days),
        recent_conversations=list(
            (await list_conversations(session, limit=RECENT_ITEMS, after=None)).items
        ),
        recent_negative_feedback=await _recent_negative_feedback(session),
    )


async def _budget(session: AsyncSession, now: datetime) -> BudgetStatus:
    settings = await load_runtime_settings(session)
    spent = await spent_today_usd(session, now=now)
    return BudgetStatus(
        spent_today_usd=spent,
        daily_budget_usd=settings.daily_budget_usd,
        share=budget_share(spent, settings.daily_budget_usd),
        level=budget_level(spent, settings.daily_budget_usd),
        enabled=settings.enabled,
        model=settings.model,
    )


async def _traffic(session: AsyncSession, since: datetime, until: datetime) -> Traffic:
    request = LLMRequestRecord
    in_window = (request.created_at >= since, request.created_at < until)
    chat = request.origin == RequestOrigin.CHAT.value

    conversations = await session.scalar(
        select(func.count()).where(
            ConversationRecord.created_at >= since, ConversationRecord.created_at < until
        )
    )
    questions = await session.scalar(select(func.count()).where(chat, *in_window))
    negative = await session.scalar(
        select(func.count())
        .select_from(AnswerFeedbackRecord)
        .join(request, request.public_id == AnswerFeedbackRecord.request_id)
        .where(AnswerFeedbackRecord.rating == Rating.DOWN.value, chat, *in_window)
    )
    median = await session.scalar(
        select(func.percentile_cont(0.5).within_group(request.duration_ms)).where(
            chat, request.status == RequestStatus.OK.value, *in_window
        )
    )
    return Traffic(
        conversations=conversations or 0,
        questions=questions or 0,
        negative_feedback=negative or 0,
        median_duration_ms=round(median) if median is not None else None,
    )


async def _daily_costs(
    session: AsyncSession, since: datetime, until: datetime, *, days: int
) -> list[DailyCostEntry]:
    request = LLMRequestRecord
    # The UTC calendar day, whatever the database session's time zone is
    day = cast(func.timezone("UTC", request.created_at), Date).label("day")
    rows = await session.execute(
        select(day, request.origin, func.sum(request.cost_usd))
        .where(request.created_at >= since, request.created_at < until)
        .group_by(day, request.origin)
    )
    filled = fill_daily_costs(
        ((row_day, origin, cost) for row_day, origin, cost in rows),
        today=since.date() + timedelta(days=days - 1),  # the UTC day, not now's local one
        days=days,
    )
    return [
        DailyCostEntry(
            day=entry.day,
            chat_usd=entry.chat_usd,
            eval_answer_usd=entry.eval_answer_usd,
            eval_judge_usd=entry.eval_judge_usd,
        )
        for entry in filled
    ]


async def _recent_negative_feedback(session: AsyncSession) -> list[NegativeFeedback]:
    feedback = AnswerFeedbackRecord
    request = LLMRequestRecord
    rows = await session.execute(
        select(
            request.public_id, ConversationRecord.public_id, request.question, feedback.updated_at
        )
        .select_from(feedback)
        .join(request, request.public_id == feedback.request_id)
        .outerjoin(ConversationRecord, ConversationRecord.id == request.conversation_id)
        .where(feedback.rating == Rating.DOWN.value)
        .order_by(feedback.updated_at.desc(), feedback.id.desc())
        .limit(RECENT_ITEMS)
    )
    return [
        NegativeFeedback(
            answer_id=answer_id,
            conversation_id=conversation_id,
            question=question[:PREVIEW_CHARS],
            rated_at=rated_at,
        )
        for answer_id, conversation_id, question, rated_at in rows
    ]
