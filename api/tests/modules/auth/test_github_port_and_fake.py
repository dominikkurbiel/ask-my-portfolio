from urllib.parse import parse_qs, urlsplit

import pytest

from app.modules.auth import FakeGitHubOAuth, GitHubOAuthPort, GitHubUser, OAuthError

JANE = GitHubUser(id=1234, login="jane-doe")
REDIRECT_URI = "http://localhost:3001/api/auth/github/callback"


# GitHubUser value object


def test_github_user_is_frozen() -> None:
    user = GitHubUser(id=1234, login="jane-doe")
    field = "login"

    with pytest.raises((AttributeError, ValueError)):
        setattr(user, field, "mallory")


def test_github_users_with_same_values_are_equal() -> None:
    assert GitHubUser(id=1234, login="jane-doe") == GitHubUser(id=1234, login="jane-doe")


def test_oauth_error_is_an_exception() -> None:
    assert issubclass(OAuthError, Exception)


# Fake satisfies the port


def test_fake_satisfies_the_port() -> None:
    port: GitHubOAuthPort = FakeGitHubOAuth({})

    assert port is not None


# Authorization URL


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def test_authorization_url_contains_state() -> None:
    fake = FakeGitHubOAuth({})

    url = fake.authorization_url(state="state-123", redirect_uri=REDIRECT_URI)

    assert _query(url)["state"] == ["state-123"]


def test_authorization_url_contains_redirect_uri() -> None:
    fake = FakeGitHubOAuth({})

    url = fake.authorization_url(state="state-123", redirect_uri=REDIRECT_URI)

    assert _query(url)["redirect_uri"] == [REDIRECT_URI]


def test_authorization_url_encodes_special_characters() -> None:
    fake = FakeGitHubOAuth({})
    state = "a&b=c d/ż"
    redirect_uri = "http://localhost:3001/api/auth/callback?x=1&y=2"

    url = fake.authorization_url(state=state, redirect_uri=redirect_uri)

    query = _query(url)
    assert query["state"] == [state]
    assert query["redirect_uri"] == [redirect_uri]


# Exchanging the code


async def test_exchange_code_returns_user_mapped_to_code() -> None:
    fake = FakeGitHubOAuth({"code-jane": JANE})

    user = await fake.exchange_code("code-jane", REDIRECT_URI)

    assert user == JANE


async def test_exchange_code_raises_oauth_error_for_unknown_code() -> None:
    fake = FakeGitHubOAuth({"code-jane": JANE})

    with pytest.raises(OAuthError):
        await fake.exchange_code("code-unknown", REDIRECT_URI)


async def test_exchange_code_raises_oauth_error_for_empty_code() -> None:
    fake = FakeGitHubOAuth({"code-jane": JANE})

    with pytest.raises(OAuthError):
        await fake.exchange_code("", REDIRECT_URI)


async def test_exchange_code_records_code_and_redirect_uri() -> None:
    fake = FakeGitHubOAuth({"code-jane": JANE})

    await fake.exchange_code("code-jane", REDIRECT_URI)

    assert fake.calls == [("code-jane", REDIRECT_URI)]


async def test_exchange_code_records_failed_calls_too() -> None:
    fake = FakeGitHubOAuth({})

    with pytest.raises(OAuthError):
        await fake.exchange_code("code-unknown", REDIRECT_URI)

    assert fake.calls == [("code-unknown", REDIRECT_URI)]


async def test_exchange_code_records_calls_in_order() -> None:
    fake = FakeGitHubOAuth({"code-jane": JANE})

    await fake.exchange_code("code-jane", "http://a.example/cb")
    await fake.exchange_code("code-jane", "http://b.example/cb")

    assert fake.calls == [
        ("code-jane", "http://a.example/cb"),
        ("code-jane", "http://b.example/cb"),
    ]


async def test_exchange_code_works_through_the_port_type() -> None:
    port: GitHubOAuthPort = FakeGitHubOAuth({"code-jane": JANE})

    user = await port.exchange_code("code-jane", REDIRECT_URI)

    assert user.id == 1234
    assert user.login == "jane-doe"
