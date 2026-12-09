"""Keyset pagination for admin lists, newest first: "the next rows after this one".

Unlike OFFSET, every page costs the same (the index jumps straight to the cursor) and rows added
while the admin reads don't shift pages, so nothing is shown twice or skipped. The cursor is the
(created_at, id) of the last row shown: created_at alone isn't unique, the id breaks ties.

The cursor is opaque to clients (base64url JSON) so its format can change without changing the
API. It isn't signed: a tampered cursor can only show another part of a list the admin may read.
"""

import base64
import binascii
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

DEFAULT_PAGE_SIZE = 25
MAX_PAGE_SIZE = 100
_MAX_CURSOR_LENGTH = 200
_URL_SAFE = re.compile(r"[A-Za-z0-9_-]+")
_TIME, _ID = "t", "i"


class InvalidCursorError(ValueError):
    """The cursor wasn't made by `encode_cursor` (or was changed since)."""


@dataclass(frozen=True)
class RequestCursor:
    created_at: datetime
    id: int


@dataclass(frozen=True)
class Page[T]:
    items: tuple[T, ...]
    # None on the last page
    next_cursor: str | None


def encode_cursor(cursor: RequestCursor) -> str:
    if cursor.created_at.utcoffset() is None:
        raise ValueError("expected a timezone-aware created_at")
    payload = json.dumps(
        {_TIME: cursor.created_at.isoformat(), _ID: cursor.id}, separators=(",", ":")
    )
    # No "=" padding: the cursor goes into a query string as it is
    return base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")


def decode_cursor(text: str) -> RequestCursor:
    if len(text) > _MAX_CURSOR_LENGTH or not _URL_SAFE.fullmatch(text):
        raise InvalidCursorError("malformed cursor")
    try:
        raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
        payload: object = json.loads(raw)
    except (binascii.Error, UnicodeDecodeError, ValueError) as error:
        raise InvalidCursorError("malformed cursor") from error
    if not isinstance(payload, dict) or set(payload) != {_TIME, _ID}:  # pyright: ignore[reportUnknownArgumentType]
        raise InvalidCursorError("malformed cursor")
    created_at, row_id = payload[_TIME], payload[_ID]  # pyright: ignore[reportUnknownVariableType]
    # bool is a subclass of int: `true` is not an id
    if not isinstance(row_id, int) or isinstance(row_id, bool) or row_id < 0:
        raise InvalidCursorError("malformed cursor")
    if not isinstance(created_at, str):
        raise InvalidCursorError("malformed cursor")
    try:
        moment = datetime.fromisoformat(created_at)
    except ValueError as error:
        raise InvalidCursorError("malformed cursor") from error
    if moment.utcoffset() is None:
        raise InvalidCursorError("malformed cursor")
    return RequestCursor(created_at=moment, id=row_id)


def paginate[T](rows: Sequence[T], limit: int, cursor_of: Callable[[T], RequestCursor]) -> Page[T]:
    """One page from `rows` fetched with LIMIT limit + 1: the extra row only says "there's more".

    The next cursor points at the last row shown, so the next page starts right after it.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    items = tuple(rows[:limit])
    has_more = len(rows) > limit
    next_cursor = encode_cursor(cursor_of(items[-1])) if has_more else None
    return Page(items=items, next_cursor=next_cursor)
