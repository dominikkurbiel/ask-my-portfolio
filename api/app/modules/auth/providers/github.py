"""The real GitHub adapter: the OAuth web flow over HTTP (GitHub docs: "Authorizing OAuth apps").

1. The browser is sent to `authorization_url` and the user approves the app on github.com.
2. GitHub redirects back with a one-time `code`; `exchange_code` trades it (with the client
   secret, server to server) for an access token, then reads the user with that token.

The access token lives only inside `exchange_code`: it is never stored, logged or sent to the
browser. No scope is requested, so it can read nothing beyond the user's public profile.
"""

from typing import cast
from urllib.parse import urlencode

import httpx
from pydantic import SecretStr

from app.modules.auth.port import GitHubUser, OAuthError

AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
TOKEN_URL = "https://github.com/login/oauth/access_token"  # noqa: S105 (a URL, not a secret)
USER_URL = "https://api.github.com/user"
# Fail fast: someone is waiting in the browser
TIMEOUT_SECONDS = 10.0


class GitHubOAuth:
    def __init__(
        self,
        client_id: str,
        client_secret: SecretStr,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        # Tests pass an httpx.MockTransport; None means the real network
        self._transport = transport

    def authorization_url(self, state: str, redirect_uri: str) -> str:
        query = urlencode(
            {
                "client_id": self._client_id,
                "redirect_uri": redirect_uri,
                "state": state,
                # Only existing GitHub accounts: nobody needs to sign up to reach a closed panel
                "allow_signup": "false",
            }
        )
        return f"{AUTHORIZE_URL}?{query}"

    async def exchange_code(self, code: str, redirect_uri: str) -> GitHubUser:
        async with httpx.AsyncClient(transport=self._transport, timeout=TIMEOUT_SECONDS) as client:
            try:
                token = await self._access_token(client, code, redirect_uri)
                return await self._user(client, token)
            except httpx.HTTPError as error:
                # Network errors and timeouts; the message names the URL, never a secret
                raise OAuthError(f"GitHub request failed: {type(error).__name__}") from error

    async def _access_token(self, client: httpx.AsyncClient, code: str, redirect_uri: str) -> str:
        response = await client.post(
            TOKEN_URL,
            data={
                "client_id": self._client_id,
                "client_secret": self._client_secret.get_secret_value(),
                "code": code,
                "redirect_uri": redirect_uri,
            },
            headers={"Accept": "application/json"},
        )
        payload = _json_object(response)
        # GitHub answers 200 even for a bad or expired code, with {"error": "bad_verification_code"}
        token = payload.get("access_token")
        if not isinstance(token, str) or not token:
            raise OAuthError(f"No access token from GitHub: {payload.get('error', 'unknown')}")
        return token

    async def _user(self, client: httpx.AsyncClient, token: str) -> GitHubUser:
        response = await client.get(
            USER_URL,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        payload = _json_object(response)
        user_id, login = payload.get("id"), payload.get("login")
        # bool is a subclass of int in Python: don't let `"id": true` through
        if not isinstance(user_id, int) or isinstance(user_id, bool) or not isinstance(login, str):
            raise OAuthError("Unexpected user data from GitHub")
        return GitHubUser(id=user_id, login=login)


def _json_object(response: httpx.Response) -> dict[str, object]:
    if response.status_code != 200:
        raise OAuthError(f"GitHub answered {response.status_code}")
    try:
        payload: object = response.json()
    except ValueError as error:
        raise OAuthError("GitHub answered with invalid JSON") from error
    if not isinstance(payload, dict):
        raise OAuthError("GitHub answered with unexpected JSON")
    # JSON object keys are always strings; json() is typed as Any, so name the shape here
    return cast("dict[str, object]", payload)
