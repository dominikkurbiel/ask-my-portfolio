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


async def continue_existing(
    session: AsyncSession, public_id: uuid.UUID | None
) -> ConversationRef | None:
    """The visitor's conversation if the server knows its id, marked as active; never a new one.

    For a question that is about to be rejected: it still shows up in the chat it was asked in,
    but a stream of rejected questions without an id adds no rows. The caller commits.
    """
    if public_id is None:
        return None
    existing = await session.scalar(
        update(ConversationRecord)
        .where(ConversationRecord.public_id == public_id)
        .values(last_message_at=func.now())
        .returning(ConversationRecord.id)
    )
    return None if existing is None else ConversationRef(id=existing, public_id=public_id)


async def continue_or_start(session: AsyncSession, public_id: uuid.UUID | None) -> ConversationRef:
    """The visitor's conversation, or a new one. The caller commits.

    The server hands out conversation ids, the browser only sends one back: an id the server
    doesn't know (made up, or from a database that was reset) starts a new conversation, with a
    new id, instead of being stored as given.
    """
    existing = await continue_existing(session, public_id)
    if existing is not None:
        return existing
    record = ConversationRecord()
    session.add(record)
    await session.flush()  # fills in the id and public_id from the database defaults
    await session.refresh(record, ["public_id"])
    return ConversationRef(id=record.id, public_id=record.public_id)
