"""Conversations: the questions a visitor asks in one chat, grouped for the admin panel."""

from app.modules.conversations.models import ConversationRecord
from app.modules.conversations.service import (
    ConversationRef,
    continue_existing,
    continue_or_start,
)

__all__ = ["ConversationRecord", "ConversationRef", "continue_existing", "continue_or_start"]
