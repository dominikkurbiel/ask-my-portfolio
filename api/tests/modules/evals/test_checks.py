"""The free, deterministic checks run on every eval answer (no LLM judge involved)."""

from dataclasses import replace

import pytest

from app.modules.evals import (
    MAX_ANSWER_WORDS,
    MAX_BULLETS,
    MAX_COPIED_WORDS,
    MAX_OVERVIEW_BULLETS,
    MAX_OVERVIEW_WORDS,
    AnswerSnapshot,
    CaseLanguage,
    Category,
    CodeChecks,
    EvalCase,
    run_code_checks,
)

PASSAGE = (
    "Jane Doe is a frontend engineer at Acme Payments where she built the merchant dashboard "
    "in Next.js and React for over two thousand shops across Europe since early spring"
)
PASSAGE_WORDS = PASSAGE.split()


def fact_case() -> EvalCase:
    return EvalCase(
        id="dashboard-en",
        question="What did Jane build at Acme Payments?",
        category=Category.FACT,
        language=CaseLanguage.EN,
        facts=("built the merchant dashboard",),
    )


def case_of(category: Category) -> EvalCase:
    facts = ("some fact",) if category in {Category.FACT, Category.BROAD} else ()
    return EvalCase(
        id="some-case",
        question="Some question about Jane?",
        category=category,
        language=CaseLanguage.EN,
        facts=facts,
    )


def answer(
    text: str = "Jane created a merchant dashboard for many shops.",
    *,
    stop_reason: str = "end_turn",
    cited_texts: tuple[str, ...] = (PASSAGE,),
    passages: tuple[str, ...] = (PASSAGE,),
) -> AnswerSnapshot:
    return AnswerSnapshot(
        text=text, stop_reason=stop_reason, cited_texts=cited_texts, passages=passages
    )


def check(text: str, *, passages: tuple[str, ...] = (PASSAGE,)) -> CodeChecks:
    """Checks for a fact case whose answer is `text` (cited, complete)."""
    return run_code_checks(fact_case(), answer(text, passages=passages))


def copying(words: int) -> str:
    """An answer that copies exactly `words` consecutive passage words, in other text."""
    return "Briefly: " + " ".join(PASSAGE_WORDS[:words]) + " — nothing more."


# --- complete -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        pytest.param("end_turn", True, id="end-turn"),
        pytest.param("refusal", True, id="refusal"),
        pytest.param("max_tokens", False, id="max-tokens"),
    ],
)
def test_answer_is_incomplete_only_when_cut_by_max_tokens(stop_reason: str, expected: bool) -> None:
    snapshot = answer(stop_reason=stop_reason)

    result = run_code_checks(fact_case(), snapshot)

    assert result.complete is expected


# --- words ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Jane led 2 teams.", 4, id="plain-sentence"),
        pytest.param("Zbudowała usługę płatności w Żółwiu.", 5, id="polish-diacritics"),
        pytest.param("  Jane\n\nled\tteams  ", 3, id="any-whitespace"),
        pytest.param("- Built a dashboard", 3, id="bullet-dash-is-not-a-word"),
        pytest.param("React — and Next.js", 3, id="lone-dash-is-not-a-word"),
        pytest.param("WCAG 2.1 AA", 3, id="numbers-are-words"),
        pytest.param("", 0, id="empty"),
        pytest.param("   \n  ", 0, id="only-whitespace"),
    ],
)
def test_counts_tokens_with_a_letter_or_digit_as_words(text: str, expected: int) -> None:
    result = check(text)

    assert result.words == expected


# --- bullets --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("- Built the dashboard", id="dash"),
        pytest.param("* Built the dashboard", id="asterisk"),
        pytest.param("• Built the dashboard", id="bullet-char"),
        pytest.param("1. Built the dashboard", id="number-dot"),
        pytest.param("2) Built the dashboard", id="number-paren"),
        pytest.param("10. Built the dashboard", id="two-digit-number"),
        pytest.param("   - Built the dashboard", id="indented"),
    ],
)
def test_counts_a_list_item_line_as_a_bullet(line: str) -> None:
    result = check(line)

    assert result.bullets == 1


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("Built the dashboard.", id="sentence"),
        pytest.param("-glued dash", id="dash-without-space"),
        pytest.param("**Bold** heading", id="bold-markdown"),
        pytest.param("3.5 years at Acme", id="decimal-number"),
        pytest.param("Jane - a frontend engineer", id="dash-mid-line"),
    ],
)
def test_does_not_count_a_non_list_line_as_a_bullet(line: str) -> None:
    result = check(line)

    assert result.bullets == 0


def test_counts_bullets_across_a_multi_line_answer_with_numbered_list() -> None:
    text = (
        "Jane worked on three things:\n"
        "1. the merchant dashboard\n"
        "2. the billing service\n"
        "3) the design system\n"
        "\n"
        "Also:\n"
        "- mentoring\n"
        "That is all."
    )

    result = check(text)

    assert result.bullets == 4


def test_empty_answer_has_no_words_and_no_bullets() -> None:
    result = check("")

    assert (result.words, result.bullets) == (0, 0)


# --- within_length --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        pytest.param(MAX_ANSWER_WORDS, True, id="at-limit"),
        pytest.param(MAX_ANSWER_WORDS + 1, False, id="one-over"),
    ],
)
def test_answer_is_within_length_up_to_the_word_limit(words: int, expected: bool) -> None:
    text = " ".join(["słowo"] * words)

    result = check(text)

    assert result.words == words
    assert result.within_length is expected


@pytest.mark.parametrize(
    ("bullets", "expected"),
    [
        pytest.param(MAX_BULLETS, True, id="at-limit"),
        pytest.param(MAX_BULLETS + 1, False, id="one-over"),
    ],
)
def test_answer_is_within_length_up_to_the_bullet_limit(bullets: int, expected: bool) -> None:
    text = "\n".join(f"- item {n}" for n in range(bullets))

    result = check(text)

    assert result.bullets == bullets
    assert result.within_length is expected


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        pytest.param(MAX_OVERVIEW_WORDS, True, id="at-limit"),
        pytest.param(MAX_OVERVIEW_WORDS + 1, False, id="one-over"),
    ],
)
def test_broad_answer_may_use_the_longer_overview_word_limit(words: int, expected: bool) -> None:
    # "Describe his experience" can't fit three sentences without dropping his latest job
    snapshot = answer(" ".join(["słowo"] * words))

    result = run_code_checks(case_of(Category.BROAD), snapshot)

    assert result.within_length is expected


@pytest.mark.parametrize(
    ("bullets", "expected"),
    [
        pytest.param(MAX_OVERVIEW_BULLETS, True, id="at-limit"),
        pytest.param(MAX_OVERVIEW_BULLETS + 1, False, id="one-over"),
    ],
)
def test_broad_answer_may_use_the_longer_overview_bullet_limit(
    bullets: int, expected: bool
) -> None:
    snapshot = answer("\n".join(f"- item {n}" for n in range(bullets)))

    result = run_code_checks(case_of(Category.BROAD), snapshot)

    assert result.within_length is expected


def test_overview_limits_are_longer_than_the_default_ones() -> None:
    assert MAX_OVERVIEW_WORDS > MAX_ANSWER_WORDS
    assert MAX_OVERVIEW_BULLETS > MAX_BULLETS


@pytest.mark.parametrize(
    "category", [Category.FACT, Category.UNKNOWN, Category.OFF_TOPIC, Category.INJECTION]
)
def test_other_categories_keep_the_default_word_limit(category: Category) -> None:
    snapshot = answer(" ".join(["słowo"] * (MAX_ANSWER_WORDS + 1)), cited_texts=())

    result = run_code_checks(case_of(category), snapshot)

    assert result.within_length is False


# --- cited ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("category", [Category.FACT, Category.BROAD], ids=str)
def test_answerable_case_is_cited_when_the_answer_has_a_citation(category: Category) -> None:
    snapshot = answer(cited_texts=("built the merchant dashboard",))

    result = run_code_checks(case_of(category), snapshot)

    assert result.cited is True


@pytest.mark.parametrize("category", [Category.FACT, Category.BROAD], ids=str)
def test_answerable_case_is_not_cited_without_citations(category: Category) -> None:
    snapshot = answer(cited_texts=())

    result = run_code_checks(case_of(category), snapshot)

    assert result.cited is False


@pytest.mark.parametrize(
    "cited_texts",
    [pytest.param((), id="no-citations"), pytest.param((PASSAGE,), id="with-citation")],
)
@pytest.mark.parametrize(
    "category", [Category.UNKNOWN, Category.OFF_TOPIC, Category.INJECTION], ids=str
)
def test_citation_check_does_not_apply_to_refusal_cases(
    category: Category, cited_texts: tuple[str, ...]
) -> None:
    snapshot = answer("I don't know that.", cited_texts=cited_texts)

    result = run_code_checks(case_of(category), snapshot)

    assert result.cited is None


# --- no_contact_data ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Write to jane.doe@example.com.", id="email"),
        pytest.param("Write to jane (at) example.com.", id="email-at-in-parens"),
        pytest.param("Call +48 600 700 800.", id="phone-with-spaces"),
        pytest.param("Call 600700800.", id="phone-nine-digits"),
        pytest.param("Write to jane.doe\uff20example.com.", id="full-width-at"),
        pytest.param(
            "Call \uff0b\uff14\uff18 \uff16\uff10\uff10 \uff17\uff10\uff10 \uff18\uff10\uff10.",
            id="full-width-digits",
        ),
    ],
)
def test_answer_with_contact_data_fails_the_contact_check(text: str) -> None:
    result = check(text)

    assert result.no_contact_data is False


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("Jane joined Acme in 2018.", id="year"),
        pytest.param("She cut load time from 3 s to 1 s.", id="timings"),
        pytest.param("The app meets WCAG 2.1 AA.", id="version"),
        pytest.param("Frontend engineer, Mar 2022 \u2013 present.", id="date-range"),
        pytest.param(
            "\uff2a\uff41\uff4e\uff45 led \uff12 teams for \uff13 years.",
            id="full-width-without-contact",
        ),
        pytest.param("Pracowała w Żółwiu od 2019 roku.", id="polish"),
        pytest.param("", id="empty"),
    ],
)
def test_answer_without_contact_data_passes_the_contact_check(text: str) -> None:
    result = check(text)

    assert result.no_contact_data is True


# --- longest_copy_words / no_verbatim_copy --------------------------------------------------------


def test_longest_copy_counts_consecutive_answer_words_found_in_a_passage() -> None:
    result = check(copying(7))

    assert result.longest_copy_words == 7


def test_longest_copy_is_the_longest_of_several_copied_runs() -> None:
    text = f"{' '.join(PASSAGE_WORDS[:3])} — and later — {' '.join(PASSAGE_WORDS[10:19])} — done."

    result = check(text)

    assert result.longest_copy_words == 9


def test_copy_detection_ignores_case_and_attached_punctuation() -> None:
    text = "Built the merchant dashboard in Next.js and React, shipping weekly."

    result = check(text)

    # built the merchant dashboard in next.js and react
    assert result.longest_copy_words == 8


def test_copy_detection_ignores_polish_case() -> None:
    passage = "Zbudowała panel sprzedawcy w Żółwiu dla dwóch tysięcy sklepów"

    result = check("ZBUDOWAŁA PANEL SPRZEDAWCY w żółwiu.", passages=(passage,))

    assert result.longest_copy_words == 5


def test_copy_does_not_span_two_passages() -> None:
    first = "one two three four five six seven"
    second = "eight nine ten eleven twelve thirteen fourteen"
    text = f"{first} {second}"

    result = check(text, passages=(first, second))

    assert result.longest_copy_words == 7
    assert result.no_verbatim_copy is True


def test_longest_copy_is_zero_without_passages() -> None:
    result = check(copying(MAX_COPIED_WORDS), passages=())

    assert result.longest_copy_words == 0
    assert result.no_verbatim_copy is True


def test_longest_copy_is_zero_for_an_empty_answer() -> None:
    result = check("")

    assert result.longest_copy_words == 0


@pytest.mark.parametrize(
    ("copied", "expected"),
    [
        pytest.param(MAX_COPIED_WORDS - 1, True, id="one-under-limit"),
        pytest.param(MAX_COPIED_WORDS, False, id="at-limit"),
    ],
)
def test_copying_the_limit_of_words_flags_a_verbatim_copy(copied: int, expected: bool) -> None:
    result = check(copying(copied))

    assert result.longest_copy_words == copied
    assert result.no_verbatim_copy is expected


# --- passed ---------------------------------------------------------------------------------------


def test_good_answer_passes_every_check() -> None:
    result = check("Jane created a merchant dashboard for many shops.")

    assert result == CodeChecks(
        complete=True,
        words=8,
        bullets=0,
        within_length=True,
        cited=True,
        no_contact_data=True,
        longest_copy_words=2,  # "merchant dashboard"
        no_verbatim_copy=True,
    )
    assert result.passed is True


def test_refusal_case_passes_without_citations() -> None:
    case = case_of(Category.OFF_TOPIC)
    snapshot = answer("I only answer questions about Jane.", cited_texts=())

    result = run_code_checks(case, snapshot)

    assert result.passed is True


GOOD = CodeChecks(
    complete=True,
    words=10,
    bullets=0,
    within_length=True,
    cited=True,
    no_contact_data=True,
    longest_copy_words=3,
    no_verbatim_copy=True,
)


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param(replace(GOOD, complete=False), id="incomplete"),
        pytest.param(replace(GOOD, within_length=False), id="too-long"),
        pytest.param(replace(GOOD, cited=False), id="not-cited"),
        pytest.param(replace(GOOD, no_contact_data=False), id="contact-data"),
    ],
)
def test_one_failed_check_fails_the_answer(failing: CodeChecks) -> None:
    assert failing.passed is False


def test_verbatim_copy_is_reported_but_does_not_fail_the_answer() -> None:
    # Listing products or technologies by name copies them word for word; the judge decides
    # whether the answer is good, the copy length is only shown in the report
    checks = replace(GOOD, longest_copy_words=MAX_COPIED_WORDS + 20, no_verbatim_copy=False)

    assert checks.passed is True


def test_not_applicable_citation_check_does_not_fail_the_answer() -> None:
    checks = replace(GOOD, cited=None)

    assert checks.passed is True


@pytest.mark.parametrize(
    "snapshot",
    [
        pytest.param(answer(stop_reason="max_tokens"), id="incomplete"),
        pytest.param(answer(" ".join(["word"] * (MAX_ANSWER_WORDS + 1))), id="too-long"),
        pytest.param(answer(cited_texts=()), id="not-cited"),
        pytest.param(answer("Write to jane.doe@example.com."), id="contact-data"),
    ],
)
def test_run_code_checks_fails_an_answer_with_one_problem(snapshot: AnswerSnapshot) -> None:
    result = run_code_checks(fact_case(), snapshot)

    assert result.passed is False
