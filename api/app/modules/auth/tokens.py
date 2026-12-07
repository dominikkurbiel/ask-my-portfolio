"""Random secrets for sign-in: session tokens (cookie value) and OAuth state (CSRF check)."""

import hashlib
import hmac
import secrets

# 32 random bytes = 256 bits: impossible to guess; base64url gives 43 characters
_TOKEN_BYTES = 32


def new_session_token() -> str:
    """The value of the session cookie. Only its hash is stored (see `hash_session_token`)."""
    return secrets.token_urlsafe(_TOKEN_BYTES)


def hash_session_token(token: str) -> str:
    """SHA-256 of a session token, as stored in the database.

    A leaked database then holds no working cookies. A plain fast hash is enough here (unlike for
    passwords): the token is random and long, so there is nothing to brute-force.
    """
    return hashlib.sha256(token.encode()).hexdigest()


def new_oauth_state() -> str:
    """A one-time value sent to GitHub and kept in a cookie, compared on the callback."""
    return secrets.token_urlsafe(_TOKEN_BYTES)


def oauth_state_matches(expected: str | None, received: str | None) -> bool:
    """True only if the callback carries the state this browser started with.

    Stops login CSRF: an attacker can't make the browser finish a sign-in it never started.
    Compared in constant time, so response timing reveals nothing about the expected value.
    """
    if not expected or not received:
        return False
    return hmac.compare_digest(expected.encode(), received.encode())
