"""Unique tags that tests put into questions to find (and delete) their own rows."""

import uuid

_DIGITS_TO_LETTERS = str.maketrans("0123456789", "ghijklmnop")


def unique_tag() -> str:
    """A random tag of letters only.

    Stored questions are masked, and digits in a plain UUID can look like a phone number: a
    tag with digits would sometimes be masked and the test couldn't find its rows.
    """
    return uuid.uuid4().hex.translate(_DIGITS_TO_LETTERS)
