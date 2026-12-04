"""The table owned by the telemetry module: one row per question asked."""

import uuid
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import DateTime, Numeric, String, Text, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class RequestStatus(StrEnum):
    OK = "ok"
    REFUSED = "refused"  # the model's safety classifiers declined to answer
    TRUNCATED = "truncated"  # the answer hit max_tokens
    ERROR = "error"
    CANCELLED = "cancelled"  # the visitor left before the answer finished
    REJECTED = "rejected"  # stopped on purpose before the model (a guardrail)


class LLMRequestRecord(Base):
    """One row per question asked (answered, failed or rejected by a guardrail): an audit log,
    rows are only ever added, never edited."""

    __tablename__ = "llm_requests"

    id: Mapped[int] = mapped_column(primary_key=True)
    # The id the browser gets (in the "done" event) to refer to this answer, e.g. for feedback.
    # Random, unlike `id`: a visitor can't guess the ids of other visitors' answers.
    public_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, unique=True, server_default=func.gen_random_uuid()
    )
    # Indexed: the daily budget sums today's costs
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    question: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(20))
    stop_reason: Mapped[str | None] = mapped_column(String(50))
    # Only the exception's class name: messages can contain internals (URLs, ids, keys)
    error: Mapped[str | None] = mapped_column(String(200))

    input_tokens: Mapped[int]
    output_tokens: Mapped[int]
    cache_read_input_tokens: Mapped[int]
    cache_write_5m_input_tokens: Mapped[int]
    cache_write_1h_input_tokens: Mapped[int]
    # Exact money: Numeric, never float. 8 decimals hold a single token's price
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 8))

    time_to_first_token_ms: Mapped[int | None]
    duration_ms: Mapped[int]

    answer: Mapped[str] = mapped_column(Text)
    # What the model was given and what it cited: the trace shown in the admin panel
    retrieved: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    sources: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
