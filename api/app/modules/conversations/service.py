"""Which conversation a question belongs to."""

import uuid
from dataclasses import dataclass

from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.conversations.models import ConversationRecord


@dataclass(frozen=True)
class ConversationRef:
    id: int  # for foreign keys, never sent out
    public_id: uuid.UUID  # what the browser keeps


async def continue_or_start(session: AsyncSession, public_id: uuid.UUID | None) -> ConversationRef:
    """The visitor's conversation, or a new one. The caller commits.

    The server hands out conversation ids, the browser only sends one back: an id the server
    doesn't know (made up, or from a database that was reset) starts a new conversation, with a
    new id, instead of being stored as given.
    """
    if public_id is not None:
        existing = await session.scalar(
            update(ConversationRecord)
            .where(ConversationRecord.public_id == public_id)
            .values(last_message_at=func.now())
            .returning(ConversationRecord.id)
        )
        if existing is not None:
            return ConversationRef(id=existing, public_id=public_id)
    record = ConversationRecord()
    session.add(record)
    await session.flush()  # fills in the id and public_id from the database defaults
    await session.refresh(record, ["public_id"])
    return ConversationRef(id=record.id, public_id=record.public_id)
