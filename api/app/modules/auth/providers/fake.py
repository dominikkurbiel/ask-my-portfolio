"""A fake GitHub for tests: users by code, no network. Records every exchange (a spy)."""

from urllib.parse import urlencode

from app.modules.auth.port import GitHubUser, OAuthError


class FakeGitHubOAuth:
    def __init__(self, users: dict[str, GitHubUser]) -> None:
        self._users = dict(users)
        self.calls: list[tuple[str, str]] = []

    def authorization_url(self, state: str, redirect_uri: str) -> str:
        query = urlencode({"state": state, "redirect_uri": redirect_uri})
        return f"https://github.example/login/oauth/authorize?{query}"

    async def exchange_code(self, code: str, redirect_uri: str) -> GitHubUser:
        self.calls.append((code, redirect_uri))
        user = self._users.get(code)
        if user is None:
            raise OAuthError("unknown code")
        return user
