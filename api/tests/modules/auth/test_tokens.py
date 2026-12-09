import re
from collections.abc import Callable

import pytest

from app.modules.auth import hash_session_token, new_oauth_state, new_session_token

URL_SAFE = re.compile(r"^[A-Za-z0-9_-]+$")
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")

GENERATORS = pytest.mark.parametrize(
    "generate",
    [new_session_token, new_oauth_state],
    ids=["session_token", "oauth_state"],
)


# Random tokens: session cookies and OAuth state


@GENERATORS
def test_random_token_has_at_least_32_bytes_of_entropy(generate: Callable[[], str]) -> None:
    token = generate()

    assert len(token) >= 43


@GENERATORS
def test_random_token_uses_only_url_safe_characters(generate: Callable[[], str]) -> None:
    token = generate()

    assert URL_SAFE.fullmatch(token)


@GENERATORS
def test_random_token_is_different_on_every_call(generate: Callable[[], str]) -> None:
    tokens = [generate() for _ in range(100)]

    assert len(set(tokens)) == 100


# Hashing a session token before it is stored


def test_hash_session_token_is_sha256_hex_digest() -> None:
    token = new_session_token()

    digest = hash_session_token(token)

    assert HEX_SHA256.fullmatch(digest)


def test_hash_session_token_matches_known_sha256_value() -> None:
    digest = hash_session_token("abc")

    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_hash_session_token_is_deterministic() -> None:
    token = new_session_token()

    first = hash_session_token(token)
    second = hash_session_token(token)

    assert first == second


def test_hash_session_token_differs_for_different_tokens() -> None:
    first, second = new_session_token(), new_session_token()

    assert hash_session_token(first) != hash_session_token(second)


def test_hash_session_token_does_not_contain_the_token() -> None:
    token = new_session_token()

    digest = hash_session_token(token)

    assert digest != token
    assert token not in digest


@pytest.mark.parametrize("token", ["", "zażółć-gęślą-jaźń", "a" * 1000])
def test_hash_session_token_handles_unusual_input(token: str) -> None:
    digest = hash_session_token(token)

    assert HEX_SHA256.fullmatch(digest)
