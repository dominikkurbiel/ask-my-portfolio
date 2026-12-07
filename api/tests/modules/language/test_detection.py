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
        pytest.param("Opowiedz o projektach", id="request-without-diacritics"),
        pytest.param("Kim jest Dominik?", id="who-is"),
        pytest.param("Ile ma lat doswiadczenia?", id="typed-without-diacritics"),
        pytest.param("Co robil w UN7?", id="two-short-words"),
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
        pytest.param("Have we co-authored anything w/ Jane?", id="we-co-w-in-english"),
        pytest.param("Has Kim worked with him?", id="kim-as-a-name"),
        pytest.param("Kim is a co-founder of the company", id="kim-and-co"),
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
        pytest.param("Python?", id="one-technology"),
        # Short Polish words also show up in English text: one alone decides nothing
        pytest.param("Co-op experience?", id="co-in-english"),
        pytest.param("MA degree?", id="ma-in-english"),
        pytest.param("Experience w/ React?", id="w-in-english"),
    ],
)
def test_text_without_language_signals_is_unknown(text: str) -> None:
    # Unknown means "no clear signal": search then reads the originals
    assert detect_language(text) is None
