"""Mask personal contact data (e-mails, phone numbers) in text before it is stored.

Rules, not a model: fast, free and predictable. Names and postal addresses can't be found
reliably this way, so they are not masked (the privacy note says so). Known gaps: numbers with
fewer than 9 digits (some countries' national format) and addresses written out in words
("jan at example dot com").
"""

import re
import unicodedata

EMAIL_PLACEHOLDER = "[email]"
PHONE_PLACEHOLDER = "[phone]"

# local-part@domain.tld: the domain needs at least one dot, so "@mention" is left alone, and a
# full stop after the address is not part of it. "(at)" and "[at]" count as "@".
_EMAIL = re.compile(
    r"[A-Za-z0-9._%+-]+(?:@|\s*[(\[]at[)\]]\s*)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
    re.IGNORECASE,
)

# A candidate: digits (or an area code in parentheses), joined by up to three spaces, dashes or
# dots ("123 - 456", "600  700"). Not "/": it would join a list of prices into one long number.
# [0-9], not \d: \d also matches digits of other scripts (full-width ones are normalised
# first). The lookbehind only stops a candidate from starting inside a number; text glued in
# front ("tel.123456789", "nr123456789") doesn't protect the number.
_PHONE_CANDIDATE = re.compile(
    r"(?<![0-9])\+?(?:\([0-9]+\)|[0-9])(?:[ .-]{0,3}(?:\([0-9]+\)|[0-9]))*"
)

# Fewer digits than this is a year, a date, a version or a price, not a phone number
_MIN_PHONE_DIGITS = 9


def mask_personal_data(text: str) -> str:
    """`text` with e-mails replaced by [email] and phone numbers by [phone].

    NFKC first: full-width digits and the full-width "@" become their ASCII forms, so they
    can't slip past.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _EMAIL.sub(EMAIL_PLACEHOLDER, text)
    return _PHONE_CANDIDATE.sub(_mask_phone, text)


def _mask_phone(match: re.Match[str]) -> str:
    candidate = match.group()
    digits = sum(character.isdigit() for character in candidate)
    return PHONE_PLACEHOLDER if digits >= _MIN_PHONE_DIGITS else candidate
