"""Mask personal contact data (e-mails, phone numbers) in text before it is stored.

Rules, not a model: fast, free and predictable. Names and postal addresses can't be found
reliably this way, so they are not masked (the privacy note says so).
"""

import re

EMAIL_PLACEHOLDER = "[email]"
PHONE_PLACEHOLDER = "[phone]"

# local-part@domain.tld: the domain needs at least one dot, so "@mention" is left alone, and a
# full stop after the address is not part of it
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")

# A candidate: digits (or an area code in parentheses), each joined to the next by at most one
# space, dash or dot. [0-9], not \d: \d also matches digits of other scripts. The lookbehind
# stops a candidate from starting in the middle of a word or a number.
_PHONE_CANDIDATE = re.compile(r"(?<![\w.])\+?(?:\([0-9]+\)|[0-9])(?:[ .-]?(?:\([0-9]+\)|[0-9]))*")

# Fewer digits than this is a year, a date, a version or a price, not a phone number
_MIN_PHONE_DIGITS = 9


def mask_personal_data(text: str) -> str:
    """`text` with e-mails replaced by [email] and phone numbers by [phone]."""
    text = _EMAIL.sub(EMAIL_PLACEHOLDER, text)
    return _PHONE_CANDIDATE.sub(_mask_phone, text)


def _mask_phone(match: re.Match[str]) -> str:
    candidate = match.group()
    digits = sum(character.isdigit() for character in candidate)
    return PHONE_PLACEHOLDER if digits >= _MIN_PHONE_DIGITS else candidate
