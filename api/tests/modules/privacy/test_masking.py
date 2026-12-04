"""Masking personal contact data (e-mails, phone numbers) before text is stored."""

import pytest

from app.modules.privacy import mask_personal_data

# E-mail addresses


@pytest.mark.parametrize(
    "email",
    [
        "jane.doe@example.com",
        "jane.doe+cv@mail.example.co.uk",
        "JANE_DOE-1@Example.ORG",
        "jane@example.com",
        "j.doe-99@sub.example.io",
    ],
)
def test_email_alone_is_replaced_by_the_email_placeholder(email: str) -> None:
    masked = mask_personal_data(email)

    assert masked == "[email]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Contact: jane.doe@example.com", "Contact: [email]"),
        ("Write to jane.doe@example.com.", "Write to [email]."),
        ("Write to jane.doe@example.com, please.", "Write to [email], please."),
        ("Jane Doe <jane.doe@example.com>", "Jane Doe <[email]>"),
        ("Jane Doe (jane.doe@example.com)", "Jane Doe ([email])"),
        ("jane.doe@example.com is her address", "[email] is her address"),
        ("E-mail:\njane.doe@example.com\n", "E-mail:\n[email]\n"),
    ],
)
def test_email_in_text_is_replaced_and_surrounding_punctuation_stays(
    text: str, expected: str
) -> None:
    masked = mask_personal_data(text)

    assert masked == expected


# Phone numbers


@pytest.mark.parametrize(
    "phone",
    [
        "+48 600 700 800",
        "+48600700800",
        "600-700-800",
        "600 700 800",
        "600.700.800",
        "(22) 123 45 67",
        "+1 (555) 123-4567",
        "+44 20 7946 0958",
        "0048 600 700 800",
        "600700800",
    ],
)
def test_phone_number_alone_is_replaced_by_a_single_phone_placeholder(phone: str) -> None:
    masked = mask_personal_data(phone)

    assert masked == "[phone]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Call +48 600 700 800.", "Call [phone]."),
        ("Call 600-700-800, or write.", "Call [phone], or write."),
        ("Phone: +1 (555) 123-4567", "Phone: [phone]"),
        ("Office (22) 123 45 67 until 5 pm", "Office [phone] until 5 pm"),
        ("(call 600 700 800)", "(call [phone])"),
        ("tel. 0048 600 700 800\nthanks", "tel. [phone]\nthanks"),
    ],
)
def test_phone_number_in_text_is_replaced_and_surrounding_text_stays(
    text: str, expected: str
) -> None:
    masked = mask_personal_data(text)

    assert masked == expected


# Numbers that are not phone numbers


@pytest.mark.parametrize(
    "text",
    [
        "2024",
        "Worked there in 2019-2023.",
        "Started on 2024-01-15.",
        "Uses Python 3.13.1 and Next.js 16.",
        "5 years of experience",
        "Ranked top 5 in the contest.",
        "All tests pass: 8/8.",
        "The answer cost $0.0546.",
        "Budget: 1 000 zł per month.",
        "Coverage reached 87.5%.",
        "Order number 12345678.",
        "Ticket 123456 was closed.",
        "Version 1.2.3, released 2024-01-15, build 42.",
    ],
)
def test_text_with_numbers_that_are_not_phone_numbers_is_unchanged(text: str) -> None:
    masked = mask_personal_data(text)

    assert masked == text


# Several items, Polish text


def test_email_and_phone_in_one_text_are_both_masked() -> None:
    text = "Write to jane@example.com or call +48 600 700 800."

    masked = mask_personal_data(text)

    assert masked == "Write to [email] or call [phone]."


def test_several_emails_are_all_masked() -> None:
    text = "jane@example.com, john@example.org and team@example.net"

    masked = mask_personal_data(text)

    assert masked == "[email], [email] and [email]"


def test_several_phone_numbers_are_all_masked() -> None:
    text = "Mobile 600 700 800, office (22) 123 45 67."

    masked = mask_personal_data(text)

    assert masked == "Mobile [phone], office [phone]."


def test_polish_text_and_characters_are_preserved_around_masked_data() -> None:
    text = "Mój e-mail: jan.kowalski@example.pl, zadzwoń: 600 700 800."

    masked = mask_personal_data(text)

    assert masked == "Mój e-mail: [email], zadzwoń: [phone]."


# Text without personal data


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "She built a billing service in Python.",
        "Zbudowała usługę płatności w Łodzi — żółć, gęś, źdźbło.",
        "Line one\nLine two\n\n",
        "# Jane Doe\n\n- **Skills:** Python, TypeScript\n- [Repo](https://github.com/example/repo)",
        "An @mention and a lone @ sign.",
    ],
)
def test_text_without_personal_data_is_returned_unchanged(text: str) -> None:
    masked = mask_personal_data(text)

    assert masked == text


# Idempotence


@pytest.mark.parametrize(
    "text",
    [
        "Write to jane@example.com or call +48 600 700 800.",
        "Mój e-mail: jan.kowalski@example.pl, zadzwoń: 600 700 800.",
        "Jane Doe <jane.doe@example.com>, +1 (555) 123-4567",
        "Nothing personal here, since 2019-2023.",
    ],
)
def test_masking_twice_gives_the_same_result_as_masking_once(text: str) -> None:
    once = mask_personal_data(text)

    twice = mask_personal_data(once)

    assert twice == once


def test_already_masked_placeholders_are_left_as_they_are() -> None:
    text = "Write to [email] or call [phone]."

    masked = mask_personal_data(text)

    assert masked == text


# Formats found in the security review (each was stored unmasked)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Call me: tel.123456789", "Call me: tel.[phone]"),
        ("nr123456789", "nr[phone]"),
        ("Phone 123  456  789 please", "Phone [phone] please"),
        ("123 - 456 - 789", "[phone]"),
        ("+48  600 700 800", "[phone]"),
    ],
)
def test_phone_numbers_glued_to_text_or_with_wider_separators_are_masked(
    text: str, expected: str
) -> None:
    assert mask_personal_data(text) == expected


def test_full_width_digits_are_masked() -> None:
    # Normalised (NFKC) first: full-width digits become ASCII digits
    assert (
        mask_personal_data("Call \uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19")
        == "Call [phone]"
    )


@pytest.mark.parametrize(
    "text",
    ["jan\uff20example.com", "jan(at)example.com", "jan [at] example.com", "jan (at) example.com"],
)
def test_lightly_disguised_emails_are_masked(text: str) -> None:
    assert mask_personal_data(text) == "[email]"


@pytest.mark.parametrize(
    "text",
    [
        "Python 3.13.1, 2019 - 2023",
        "Prices: 12.50 / 13.75 / 14.00",
        "Scored 3.5 on a 1-5 scale",
    ],
)
def test_wider_separators_do_not_join_short_numbers_into_a_phone(text: str) -> None:
    assert mask_personal_data(text) == text
