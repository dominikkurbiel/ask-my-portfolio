"""language_of_path: a content file's language from its name (cv.pl.md is Polish)."""

import pytest

from app.modules.language import language_of_path


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        pytest.param("cv.md", "en", id="plain-name-is-english"),
        pytest.param("cv.pl.md", "pl", id="pl-suffix"),
        pytest.param("notes/about.pl.md", "pl", id="in-a-folder"),
        pytest.param("CV.PL.MD", "pl", id="any-case"),
        pytest.param("plan.md", "en", id="pl-inside-a-name-is-not-a-suffix"),
        pytest.param("README.md", "en", id="readme"),
    ],
)
def test_language_of_path(path: str, expected: str) -> None:
    assert language_of_path(path) == expected
