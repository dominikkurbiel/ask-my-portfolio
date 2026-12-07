"""The port: what sign-in needs from GitHub, without depending on how it is called.

Endpoints and tests use only these types; the real adapter speaks HTTP to github.com, the fake
answers from a dictionary.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GitHubUser:
    """Who signed in. `id` decides access: it never changes, unlike `login`."""

    id: int
    login: str


class OAuthError(Exception):
    """The code couldn't be exchanged or the user couldn't be read (expired code, GitHub down)."""


class GitHubOAuthPort(Protocol):
    def authorization_url(self, state: str, redirect_uri: str) -> str:
        """The GitHub page the browser is sent to, to approve the sign-in."""
        ...

    async def exchange_code(self, code: str, redirect_uri: str) -> GitHubUser:
        """Trade the one-time code from the callback for the signed-in user.

        Raises OAuthError when that fails.
        """
        ...
