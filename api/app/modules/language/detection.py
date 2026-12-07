"""Telling Polish from English in a sentence: the two languages the assistant answers in.

A small heuristic, not a general language detector: it counts common function words of each
language, plus Polish diacritics, and returns None whenever the text gives no clear signal
(a list of technologies, a name, dates). Callers treat None as "don't act on it".
"""

import re
from typing import Literal

type Language = Literal["pl", "en"]

# Frequent words of one language only. Words both languages use ("a", "i", "to", "on", "do")
# are left out: they would count for the wrong one.
_POLISH = frozenset(
    [
        "czy",
        "jak",
        "jakie",
        "jaki",
        "jaka",
        "jakich",
        "jest",
        "był",
        "była",
        "było",
        "są",
        "ma",
        "miał",
        "miała",
        "się",
        "nie",
        "tak",
        "na",
        "w",
        "we",
        "z",
        "ze",
        "oraz",
        "dla",
        "jego",
        "jej",
        "przy",
        "od",
        "po",
        "że",
        "co",
        "gdzie",
        "kiedy",
        "który",
        "która",
        "które",
        "także",
        "również",
        "ten",
        "ta",
        "też",
        "ale",
        "lub",
        "bez",
        "nad",
        "pod",
        "przez",
    ]
)
_ENGLISH = frozenset(
    [
        "the",
        "and",
        "of",
        "for",
        "with",
        "in",
        "at",
        "is",
        "was",
        "are",
        "were",
        "he",
        "his",
        "him",
        "she",
        "her",
        "has",
        "have",
        "had",
        "did",
        "does",
        "what",
        "which",
        "who",
        "how",
        "where",
        "when",
        "any",
        "from",
        "by",
        "as",
        "that",
        "this",
        "it",
        "an",
        "about",
        "also",
        "both",
        "or",
        "not",
        "but",
        "into",
        "built",
        "worked",
    ]
)
_POLISH_LETTERS = frozenset("ąćęłńóśźż")
_WORD = re.compile(r"[^\W\d_]+")


def detect_language(text: str) -> Language | None:
    """The language with more signals in `text` ("pl" or "en"), or None on a tie."""
    polish = english = 0
    for word in _WORD.findall(text.casefold()):
        if word in _POLISH or any(char in _POLISH_LETTERS for char in word):
            polish += 1
        elif word in _ENGLISH:
            english += 1
    if polish > english:
        return "pl"
    if english > polish:
        return "en"
    return None
