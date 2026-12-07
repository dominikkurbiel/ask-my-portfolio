"""Where the browser goes after sign-in: only back into the admin panel (no open redirect)."""

import re
from urllib.parse import unquote

DEFAULT_ADMIN_PATH = "/admin"
_MAX_LENGTH = 512
# "/admin" itself, or followed by a path, a query or a fragment ("/administrator" is not inside)
_ADMIN_PATH = re.compile(r"^/admin(?:[/?#].*)?$", re.DOTALL)
# Whitespace and control characters (header injection via \r\n), and backslashes, which browsers
# treat as "/" (so "/\evil.example" would become "//evil.example", another host)
_FORBIDDEN = re.compile(r"[\s\x00-\x1f\x7f\\]")


def safe_admin_redirect(next_path: str | None) -> str:
    """`next_path` if it is a plain path inside /admin on this origin, else "/admin".

    The path is checked both as given and percent-decoded, so "%2f.." can't sneak past.
    """
    if not next_path or len(next_path) > _MAX_LENGTH:
        return DEFAULT_ADMIN_PATH
    decoded = unquote(next_path)
    for candidate in (next_path, decoded):
        if _FORBIDDEN.search(candidate) or not _ADMIN_PATH.match(candidate):
            return DEFAULT_ADMIN_PATH
        path = re.split(r"[?#]", candidate, maxsplit=1)[0]
        if any(segment in {".", ".."} for segment in path.split("/")):
            return DEFAULT_ADMIN_PATH
    return next_path
