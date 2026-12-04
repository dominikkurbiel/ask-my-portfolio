"""The table owned by the feedback module: at most one rating per answer."""

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class Rating(StrEnum):
    UP = "up"
    DOWN = "down"


class AnswerFeedbackRecord(Base):
    """A visitor's rating of one answer.

    Its own table, not a column on llm_requests: that table is an append-only log, while a
    rating can change (👍, then 👎). Rating again overwrites the row.
    """

    __tablename__ = "answer_feedback"

    id: Mapped[int] = mapped_column(primary_key=True)
    # The answer's public id. Unique: one rating per answer. Deleted with the answer when old
    # logs are cleaned up.
    request_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("llm_requests.public_id", ondelete="CASCADE"), unique=True
    )
    rating: Mapped[str] = mapped_column(String(10))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
