"""Admin: what the admin panel reads and changes, put together from the other modules."""

from app.modules.admin.pagination import (
    DEFAULT_PAGE_SIZE,
    MAX_PAGE_SIZE,
    InvalidCursorError,
    Page,
    RequestCursor,
    decode_cursor,
    encode_cursor,
    paginate,
)

__all__ = [
    "DEFAULT_PAGE_SIZE",
    "MAX_PAGE_SIZE",
    "InvalidCursorError",
    "Page",
    "RequestCursor",
    "decode_cursor",
    "encode_cursor",
    "paginate",
]
