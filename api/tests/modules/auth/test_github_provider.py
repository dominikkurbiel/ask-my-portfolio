"""The real GitHub adapter against an httpx MockTransport: no network, GitHub's answers scripted."""

from collections.abc import Callable
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pydantic import SecretStr

from app.modules.auth import GitHubOAuth, GitHubOAuthPort, GitHubUser, OAuthError

REDIRECT_URI = "http://localhost:3001/api/auth/github/callback"
SECRET = "client-secret-value"  # noqa: S105 (a test value)

type Handler = Callable[[httpx.Request], httpx.Response]


def github(handler: Handler) -> GitHubOAuth:
    return GitHubOAuth("client-id", SecretStr(SECRET), transport=httpx.MockTransport(handler))


def happy_github(seen: list[httpx.Request]) -> Handler:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/login/oauth/access_token":
            return httpx.Response(200, json={"access_token": "gho_token", "token_type": "bearer"})
        return httpx.Response(200, json={"id": 1234, "login": "jane-doe", "email": None})

    return handle


def test_adapter_satisfies_the_port() -> None:
    port: GitHubOAuthPort = github(happy_github([]))

    assert port is not None


def test_authorization_url_points_at_github_with_the_flow_parameters() -> None:
    url = github(happy_github([])).authorization_url(state="s-1", redirect_uri=REDIRECT_URI)

    parts = urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.path) == (
        "https",
        "github.com",
        "/login/oauth/authorize",
    )
    query = parse_qs(parts.query)
    assert query["client_id"] == ["client-id"]
    assert query["redirect_uri"] == [REDIRECT_URI]
    assert query["state"] == ["s-1"]
    assert query["allow_signup"] == ["false"]
    assert "scope" not in query  # public profile only
    assert SECRET not in url


async def test_exchange_code_trades_the_code_and_reads_the_user() -> None:
    seen: list[httpx.Request] = []

    user = await github(happy_github(seen)).exchange_code("code-1", REDIRECT_URI)

    assert user == GitHubUser(id=1234, login="jane-doe")
    token_request, user_request = seen
    form = parse_qs(token_request.content.decode())
    assert token_request.method == "POST"
    assert form == {
        "client_id": ["client-id"],
        "client_secret": [SECRET],
        "code": ["code-1"],
        "redirect_uri": [REDIRECT_URI],
    }
    assert token_request.headers["accept"] == "application/json"
    assert user_request.url == "https://api.github.com/user"
    assert user_request.headers["authorization"] == "Bearer gho_token"


def always(response: httpx.Response) -> Handler:
    def handle(request: httpx.Request) -> httpx.Response:
        return response

    return handle


def token_then(user_response: httpx.Response) -> Handler:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/login/oauth/access_token":
            return httpx.Response(200, json={"access_token": "gho_token"})
        return user_response

    return handle


@pytest.mark.parametrize(
    "handler",
    [
        # GitHub's answer to an expired or reused code: 200 with an error field
        always(httpx.Response(200, json={"error": "bad_verification_code"})),
        always(httpx.Response(200, json={"access_token": ""})),
        always(httpx.Response(500, text="oops")),
        always(httpx.Response(200, text="not json")),
        always(httpx.Response(200, json=["a", "list"])),
        token_then(httpx.Response(401, json={"message": "Bad credentials"})),
        token_then(httpx.Response(200, json={"login": "jane-doe"})),
        token_then(httpx.Response(200, json={"id": "1234", "login": "jane-doe"})),
        token_then(httpx.Response(200, json={"id": True, "login": "jane-doe"})),
        token_then(httpx.Response(200, json={"id": 1234})),
    ],
    ids=[
        "bad_code",
        "empty_token",
        "token_server_error",
        "token_not_json",
        "token_not_object",
        "user_unauthorized",
        "user_without_id",
        "user_id_as_string",
        "user_id_as_bool",
        "user_without_login",
    ],
)
async def test_exchange_code_raises_oauth_error_when_github_says_no(handler: Handler) -> None:
    with pytest.raises(OAuthError):
        await github(handler).exchange_code("code-1", REDIRECT_URI)


async def test_network_failure_becomes_oauth_error_without_the_secret() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    with pytest.raises(OAuthError) as caught:
        await github(handle).exchange_code("code-1", REDIRECT_URI)

    assert SECRET not in str(caught.value)
