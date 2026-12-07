"""Telling Polish from English in a sentence: the two languages the assistant answers in.

A small heuristic, not a general language detector: it counts common function words of each
language, plus Polish diacritics, and returns None whenever the text gives no clear signal
(a list of technologies, a name, dates).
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
        "miał",
        "miała",
        "się",
        "nie",
        "tak",
        "oraz",
        "dla",
        "jego",
        "jej",
        "przy",
        "że",
        "gdzie",
        "kiedy",
        "który",
        "która",
        "które",
        "także",
        "również",
        "ten",
        "też",
        "ale",
        "lub",
        "bez",
        "nad",
        "pod",
        "przez",
        "opowiedz",
        "powiedz",
        "ile",
        "kim",
        "czym",
        "czego",
        "mi",
    ]
)
# Short Polish words that also turn up in English text ("MA degree", "w/ React", "Co-op"):
# one of them alone decides nothing, two or more count as a Polish signal.
_WEAK_POLISH = frozenset(
    [
        "ma",
        "w",
        "we",
        "z",
        "ze",
        "na",
        "od",
        "po",
        "co",
        "ta",
        "o",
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
    polish = weak = english = 0
    for word in _WORD.findall(text.casefold()):
        if word in _POLISH or any(char in _POLISH_LETTERS for char in word):
            polish += 1
        elif word in _WEAK_POLISH:
            weak += 1
        elif word in _ENGLISH:
            english += 1
    if polish or weak >= 2:
        polish += weak
    if polish > english:
        return "pl"
    if english > polish:
        return "en"
    return None
