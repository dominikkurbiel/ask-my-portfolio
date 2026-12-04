"""Saving a rating: only answers the model actually gave can be rated."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.feedback.models import AnswerFeedbackRecord, Rating
from app.modules.telemetry import LLMRequestRecord, RequestStatus

# Answers the visitor saw in full or in part from the model. Errors, cancelled streams and
# guardrail rejections have nothing to rate.
RATEABLE_STATUSES = frozenset({RequestStatus.OK, RequestStatus.TRUNCATED, RequestStatus.REFUSED})


async def save_feedback(session: AsyncSession, request_id: uuid.UUID, rating: Rating) -> bool:
    """Store (or replace) the rating of an answer; False if there is no such rateable answer.

    The caller commits.
    """
    rateable = await session.scalar(
        select(LLMRequestRecord.id).where(
            LLMRequestRecord.public_id == request_id,
            LLMRequestRecord.status.in_([status.value for status in RATEABLE_STATUSES]),
        )
    )
    if rateable is None:
        return False
    # Upsert: one statement, so two quick clicks can't race into two rows (or a unique error)
    statement = insert(AnswerFeedbackRecord).values(request_id=request_id, rating=rating.value)
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=[AnswerFeedbackRecord.request_id],
            set_={"rating": statement.excluded.rating, "updated_at": func.now()},
        )
    )
    return True
