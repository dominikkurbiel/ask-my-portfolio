import pytest

from app.modules.auth import safe_admin_redirect

DEFAULT = "/admin"


@pytest.mark.parametrize(
    "next_path",
    [
        "/admin",
        "/admin/",
        "/admin/costs",
        "/admin/conversations?page=2",
        "/admin#traces",
    ],
)
def test_admin_path_is_returned_unchanged(next_path: str) -> None:
    assert safe_admin_redirect(next_path) == next_path


def test_admin_path_at_length_limit_is_accepted() -> None:
    next_path = "/admin/" + "a" * (512 - len("/admin/"))

    assert safe_admin_redirect(next_path) == next_path


def test_missing_next_path_goes_to_admin() -> None:
    assert safe_admin_redirect(None) == DEFAULT


@pytest.mark.parametrize(
    "next_path",
    [
        "",
        "admin",
        "/",
        "/chat",
        "/administrator",
        "/admin-evil",
        "//evil.example",
        "https://evil.example/admin",
        "http://localhost:3001/admin",
        "/admin/../api/secret",
        "/admin/..%2f..%2fapi",
        "/\\evil.example",
        "/admin\\..\\x",
        "/admin\nSet-Cookie: x=y",
        "/admin\r\n",
        "/admin/\t",
        " /admin",
        "javascript:alert(1)",
    ],
    ids=[
        "empty",
        "relative",
        "root",
        "outside_admin",
        "admin_prefix_word",
        "admin_prefix_dash",
        "protocol_relative",
        "absolute_external",
        "absolute_same_host",
        "dot_dot_traversal",
        "encoded_traversal",
        "backslash_host",
        "backslash_traversal",
        "header_injection",
        "trailing_crlf",
        "trailing_tab",
        "leading_space",
        "javascript_scheme",
    ],
)
def test_unsafe_next_path_falls_back_to_admin(next_path: str) -> None:
    assert safe_admin_redirect(next_path) == DEFAULT


def test_too_long_admin_path_falls_back_to_admin() -> None:
    next_path = "/admin/" + "a" * (513 - len("/admin/"))

    assert safe_admin_redirect(next_path) == DEFAULT
