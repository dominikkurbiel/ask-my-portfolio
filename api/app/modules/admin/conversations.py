"""What the admin panel reads about conversations: the list, and one conversation in full.

Read-only queries over three modules' tables (conversations, telemetry, feedback), joined here,
so none of those modules has to know about the others or about the admin panel.
"""

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel
from sqlalchemy import Row, func, select, tuple_
from sqlalchemy.dialects.postgresql import aggregate_order_by
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.admin.pagination import Page, RequestCursor, paginate
from app.modules.conversations import ConversationRecord
from app.modules.feedback import AnswerFeedbackRecord, Rating
from app.modules.telemetry import LLMRequestRecord

# One row of the list query: id, public_id, created_at, last_message_at, question_count,
# first_question, cost_usd, has_negative_feedback
type SummaryRow = Row[int, uuid.UUID, datetime, datetime, int, Any, Decimal, Any]

# Enough to recognise a conversation in a list; the detail view has the full text
PREVIEW_CHARS = 200


class ConversationSummary(BaseModel):
    id: uuid.UUID
    created_at: datetime
    last_message_at: datetime
    question_count: int
    first_question: str
    cost_usd: Decimal
    # At least one 👎: worth a look
    has_negative_feedback: bool


class RetrievedChunk(BaseModel):
    """A chunk the search gave the model, with its similarity score."""

    chunk_id: int
    document_path: str
    heading_path: list[str]
    score: float
    pinned: bool = False


class CitedSource(BaseModel):
    """A chunk the model cited in its answer."""

    chunk_id: int
    document_path: str
    heading_path: list[str]


class QuestionTrace(BaseModel):
    """One question of a conversation: what was asked, answered, retrieved, cited and paid."""

    id: uuid.UUID
    created_at: datetime
    question: str
    answer: str
    status: str
    stop_reason: str | None
    error: str | None
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cost_usd: Decimal
    time_to_first_token_ms: int | None
    duration_ms: int
    rating: Rating | None
    retrieved: list[RetrievedChunk]
    sources: list[CitedSource]


class ConversationDetail(BaseModel):
    id: uuid.UUID
    created_at: datetime
    last_message_at: datetime
    questions: list[QuestionTrace]


async def list_conversations(
    session: AsyncSession, *, limit: int, after: RequestCursor | None
) -> Page[ConversationSummary]:
    """Conversations newest first (by when they started, so a new question doesn't reorder
    pages being read), `limit` at a time, starting after the `after` cursor."""
    conversation = ConversationRecord
    request = LLMRequestRecord
    feedback = AnswerFeedbackRecord
    statement = (
        select(
            conversation.id,
            conversation.public_id,
            conversation.created_at,
            conversation.last_message_at,
            func.count(request.id).label("question_count"),
            # The first question by id; '' for a conversation whose question wasn't recorded
            func.coalesce(
                func.array_agg(aggregate_order_by(request.question, request.id))[1], ""
            ).label("first_question"),
            func.coalesce(func.sum(request.cost_usd), 0).label("cost_usd"),
            func.coalesce(func.bool_or(feedback.rating == Rating.DOWN.value), False).label(
                "has_negative_feedback"
            ),
        )
        .outerjoin(request, request.conversation_id == conversation.id)
        .outerjoin(feedback, feedback.request_id == request.public_id)
        .group_by(conversation.id)
        .order_by(conversation.created_at.desc(), conversation.id.desc())
        .limit(limit + 1)
    )
    if after is not None:
        # Row comparison: strictly older, or as old with a smaller id (created_at isn't unique)
        statement = statement.where(
            tuple_(conversation.created_at, conversation.id) < tuple_(after.created_at, after.id)
        )
    rows = (await session.execute(statement)).all()
    page = paginate(rows, limit, _cursor_of)
    return Page(items=tuple(_summary(row) for row in page.items), next_cursor=page.next_cursor)


async def get_conversation(
    session: AsyncSession, public_id: uuid.UUID
) -> ConversationDetail | None:
    record = await session.scalar(
        select(ConversationRecord).where(ConversationRecord.public_id == public_id)
    )
    if record is None:
        return None
    rows = (
        await session.execute(
            select(LLMRequestRecord, AnswerFeedbackRecord.rating)
            .outerjoin(
                AnswerFeedbackRecord, AnswerFeedbackRecord.request_id == LLMRequestRecord.public_id
            )
            .where(LLMRequestRecord.conversation_id == record.id)
            .order_by(LLMRequestRecord.created_at, LLMRequestRecord.id)
        )
    ).all()
    return ConversationDetail(
        id=record.public_id,
        created_at=record.created_at,
        last_message_at=record.last_message_at,
        questions=[_trace(request, rating) for request, rating in rows],
    )


def _cursor_of(row: SummaryRow) -> RequestCursor:
    return RequestCursor(created_at=row.created_at, id=row.id)


def _summary(row: SummaryRow) -> ConversationSummary:
    return ConversationSummary(
        id=row.public_id,
        created_at=row.created_at,
        last_message_at=row.last_message_at,
        question_count=row.question_count,
        first_question=row.first_question[:PREVIEW_CHARS],
        cost_usd=row.cost_usd,
        has_negative_feedback=row.has_negative_feedback,
    )


def _trace(request: LLMRequestRecord, rating: str | None) -> QuestionTrace:
    return QuestionTrace(
        id=request.public_id,
        created_at=request.created_at,
        question=request.question,
        answer=request.answer,
        status=request.status,
        stop_reason=request.stop_reason,
        error=request.error,
        model=request.model,
        input_tokens=request.input_tokens,
        output_tokens=request.output_tokens,
        cache_read_input_tokens=request.cache_read_input_tokens,
        cost_usd=request.cost_usd,
        time_to_first_token_ms=request.time_to_first_token_ms,
        duration_ms=request.duration_ms,
        rating=Rating(rating) if rating is not None else None,
        retrieved=[RetrievedChunk.model_validate(item) for item in request.retrieved],
        sources=[CitedSource.model_validate(item) for item in request.sources],
    )
