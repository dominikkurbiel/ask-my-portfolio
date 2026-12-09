"""The table owned by the conversations module: one row per chat a visitor has open."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class ConversationRecord(Base):
    """A visitor's chat: the questions in it are llm_requests rows pointing here.

    Only groups questions for the admin panel; what the visitor sees after a refresh is kept in
    their own browser, and no endpoint gives a conversation back to visitors.
    """

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True)
    # The id the browser keeps and sends with each question. Random, so it can't be guessed.
    public_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, unique=True, server_default=func.gen_random_uuid()
    )
    # Indexed: the admin panel lists conversations newest first
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    last_message_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
