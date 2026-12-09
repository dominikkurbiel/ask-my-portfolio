import pytest

from app.modules.auth import is_admin


def test_user_in_allowed_ids_is_admin() -> None:
    assert is_admin(1234, frozenset({1234, 5678})) is True


@pytest.mark.parametrize("github_user_id", [9999, 0, -1234])
def test_user_not_in_allowed_ids_is_not_admin(github_user_id: int) -> None:
    assert is_admin(github_user_id, frozenset({1234, 5678})) is False


def test_empty_allowed_ids_lets_nobody_in() -> None:
    assert is_admin(1234, frozenset()) is False
