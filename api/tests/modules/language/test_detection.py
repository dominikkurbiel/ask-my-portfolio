"""detect_language: Polish or English from a sentence, or None when the text can't tell."""

import pytest

from app.modules.language import detect_language


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Czy pracował z wideo na żywo?", id="question-with-diacritics"),
        pytest.param("Jakie ma projekty poboczne?", id="question-without-diacritics"),
        pytest.param("Czy zna Pythona?", id="short-question"),
        pytest.param(
            "Obsługiwała ona zdarzenia RTMP, nadawanie w Mux Studio oraz restreaming.",
            id="answer-with-product-names",
        ),
        pytest.param("Tak.", id="yes"),
    ],
)
def test_polish_text_is_polish(text: str) -> None:
    assert detect_language(text) == "pl"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Has he done any web performance work?", id="question"),
        pytest.param("What did he study?", id="short-question"),
        pytest.param(
            "Built most of the producer console for Mux live video: RTMP events, Mux Studio "
            "broadcasting and restreaming.",
            id="cv-sentence",
        ),
        pytest.param("He studied in Katowice and Łódź.", id="polish-place-names"),
    ],
)
def test_english_text_is_english(text: str) -> None:
    assert detect_language(text) == "en"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("Next.js, React, TypeScript.", id="only-technologies"),
        pytest.param("Collab Board", id="only-a-name"),
        pytest.param("2021 - 2023", id="only-dates"),
    ],
)
def test_text_without_language_signals_is_unknown(text: str) -> None:
    # Unknown means "don't act on it": nothing is filtered on a guess
    assert detect_language(text) is None
