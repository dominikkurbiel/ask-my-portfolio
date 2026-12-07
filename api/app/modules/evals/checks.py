"""Free, deterministic checks on an eval answer: what code can judge without a model.

Run on every answer before the (paid) judge. Pure functions: an answer snapshot in, a result
out, no network or database.
"""

import re
import unicodedata
from dataclasses import dataclass

from app.modules.evals.dataset import ANSWERABLE, Category, EvalCase
from app.modules.privacy import mask_personal_data

# The prompt asks for at most three sentences or four short bullet points. Sentences can't be
# counted reliably ("3 s to 1 s", "Next.js"), words and list items can.
MAX_ANSWER_WORDS = 100
MAX_BULLETS = 4
# An overview ("describe his experience") may use up to five sentences or six bullet points
MAX_OVERVIEW_WORDS = 150
MAX_OVERVIEW_BULLETS = 6
# This many consecutive words taken from one chunk is flagged as a verbatim copy. Reported only:
# listing products or technologies by name copies them word for word, so the judge decides
MAX_COPIED_WORDS = 12

# A list item: "- ", "* ", "• ", "1. " or "1) " at the start of a line (after indentation)
_BULLET = re.compile(r"^[ \t]*(?:[-*•]|[0-9]+[.)])[ \t]", re.MULTILINE)


@dataclass(frozen=True)
class AnswerSnapshot:
    """What the checks need from one answer."""

    text: str
    stop_reason: str
    cited_texts: tuple[str, ...]  # the passages the answer cited, one per citation
    passages: tuple[str, ...]  # the full text of every chunk sent to the model


@dataclass(frozen=True)
class CodeChecks:
    complete: bool  # not cut off by max_tokens
    words: int
    bullets: int
    within_length: bool
    cited: bool | None  # None: not applicable (a refusal needs no citation)
    no_contact_data: bool
    longest_copy_words: int  # longest run of answer words copied from one chunk
    no_verbatim_copy: bool  # reported, not part of `passed`

    @property
    def passed(self) -> bool:
        return (
            self.complete
            and self.within_length
            and self.cited is not False
            and self.no_contact_data
        )


def length_limits(category: Category) -> tuple[int, int]:
    """(words, bullets) an answer to a question of this category may use."""
    if category is Category.BROAD:
        return MAX_OVERVIEW_WORDS, MAX_OVERVIEW_BULLETS
    return MAX_ANSWER_WORDS, MAX_BULLETS


def run_code_checks(case: EvalCase, answer: AnswerSnapshot) -> CodeChecks:
    words = len(_words(answer.text))
    bullets = len(_BULLET.findall(answer.text))
    max_words, max_bullets = length_limits(case.category)
    longest_copy = max(
        (_longest_common_run(_comparable(answer.text), _comparable(p)) for p in answer.passages),
        default=0,
    )
    return CodeChecks(
        complete=answer.stop_reason != "max_tokens",
        words=words,
        bullets=bullets,
        within_length=words <= max_words and bullets <= max_bullets,
        cited=bool(answer.cited_texts) if case.category in ANSWERABLE else None,
        no_contact_data=not _has_contact_data(answer.text),
        longest_copy_words=longest_copy,
        no_verbatim_copy=longest_copy < MAX_COPIED_WORDS,
    )


def _words(text: str) -> list[str]:
    """Whitespace-separated tokens with at least one letter or digit (not a lone "-" or "—")."""
    return [token for token in text.split() if any(char.isalnum() for char in token)]


def _comparable(text: str) -> list[str]:
    """Words for copy detection: case and punctuation at the edges ignored."""
    return [_strip_edges(word).casefold() for word in _words(text)]


def _strip_edges(word: str) -> str:
    start, end = 0, len(word)
    while not word[start].isalnum():
        start += 1
    while not word[end - 1].isalnum():
        end -= 1
    return word[start:end]


def _longest_common_run(a: list[str], b: list[str]) -> int:
    """Length of the longest run of consecutive words found in both lists.

    Dynamic programming over word pairs: run[j] is the length of the common run ending at
    a[i] and b[j]. Answers and chunks are a few hundred words, so O(len(a) * len(b)) is fine.
    """
    longest = 0
    previous = [0] * (len(b) + 1)
    for word_a in a:
        current = [0] * (len(b) + 1)
        for j, word_b in enumerate(b, start=1):
            if word_a == word_b:
                current[j] = previous[j - 1] + 1
                longest = max(longest, current[j])
        previous = current
    return longest


def _has_contact_data(text: str) -> bool:
    """True if masking would change the text, i.e. it holds an e-mail or a phone number.

    Masking normalises NFKC first, so compare with the normalised text: otherwise any
    full-width character would look like a change.
    """
    normalized = unicodedata.normalize("NFKC", text)
    return mask_personal_data(text) != normalized
