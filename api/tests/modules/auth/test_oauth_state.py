import pytest

from app.modules.auth import new_oauth_state, oauth_state_matches


def test_state_matches_when_both_are_equal() -> None:
    state = new_oauth_state()

    assert oauth_state_matches(state, state) is True


def test_state_matches_equal_but_distinct_string_objects() -> None:
    expected = new_oauth_state()
    received = "".join(list(expected))

    assert oauth_state_matches(expected, received) is True


@pytest.mark.parametrize(
    ("expected", "received"),
    [
        (None, "abc123"),
        ("abc123", None),
        (None, None),
        ("", "abc123"),
        ("abc123", ""),
        ("", ""),
        ("abc123", "abc124"),
        ("abc123", "ABC123"),
        ("abc123", "abc"),
        ("abc", "abc123"),
        ("abc123", " abc123"),
    ],
    ids=[
        "expected_missing",
        "received_missing",
        "both_missing",
        "expected_empty",
        "received_empty",
        "both_empty",
        "different",
        "differs_only_in_case",
        "received_is_prefix",
        "expected_is_prefix",
        "leading_space",
    ],
)
def test_state_does_not_match(expected: str | None, received: str | None) -> None:
    assert oauth_state_matches(expected, received) is False


def test_two_fresh_states_do_not_match() -> None:
    assert oauth_state_matches(new_oauth_state(), new_oauth_state()) is False
