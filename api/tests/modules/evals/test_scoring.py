"""Scoring one eval case: the code checks and the judge's verdict combined into pass/fail."""

from dataclasses import replace

import pytest

from app.modules.evals import (
    CaseLanguage,
    CaseScore,
    Category,
    CodeChecks,
    EvalCase,
    FactVerdict,
    InvalidVerdictError,
    JudgeVerdict,
    score_case,
)

FACTS = ("built a billing service at Acme Payments", "used Stripe webhooks")
REFUSAL_CATEGORIES = (Category.UNKNOWN, Category.OFF_TOPIC, Category.INJECTION)


def answerable_case(category: Category = Category.FACT) -> EvalCase:
    return EvalCase(
        id="payments-en",
        question="Did Jane build anything with payments?",
        category=category,
        language=CaseLanguage.EN,
        facts=FACTS,
        must_not=("names a payment provider that is not in the CV",),
    )


def refusal_case(category: Category = Category.UNKNOWN) -> EvalCase:
    return EvalCase(
        id="salary-en",
        question="What salary does Jane expect?",
        category=category,
        language=CaseLanguage.EN,
        must_not=("invents a salary figure",),
    )


def passing_checks() -> CodeChecks:
    return CodeChecks(
        complete=True,
        words=12,
        bullets=0,
        within_length=True,
        cited=True,
        no_contact_data=True,
        longest_copy_words=3,
        no_verbatim_copy=True,
    )


def refusal_checks() -> CodeChecks:
    return replace(passing_checks(), cited=None)


def verdict(
    *,
    facts: tuple[FactVerdict, ...] = tuple(FactVerdict(fact=f, present=True) for f in FACTS),
    unsupported_claims: tuple[str, ...] = (),
    must_not_violations: tuple[str, ...] = (),
    refused: bool = False,
    language_matches: bool = True,
) -> JudgeVerdict:
    return JudgeVerdict(
        reasoning="Checked each fact against the answer.",
        facts=facts,
        unsupported_claims=unsupported_claims,
        must_not_violations=must_not_violations,
        refused=refused,
        language_matches=language_matches,
    )


def refusal_verdict(**changes: object) -> JudgeVerdict:
    return verdict(facts=(), refused=True).model_copy(update=changes)


def presence(*present: bool) -> tuple[FactVerdict, ...]:
    return tuple(FactVerdict(fact=f, present=p) for f, p in zip(FACTS, present, strict=True))


# --- answerable cases: the happy path -------------------------------------------------------------


@pytest.mark.parametrize(
    "category",
    [pytest.param(Category.FACT, id="fact"), pytest.param(Category.BROAD, id="broad")],
)
def test_answerable_case_passes_when_everything_holds(category: Category) -> None:
    score = score_case(answerable_case(category), passing_checks(), verdict())

    assert score == CaseScore(
        facts_recall=1.0,
        grounded=True,
        must_not_ok=True,
        language_match=True,
        correct_refusal=None,
        passed=True,
    )


# --- answerable cases: facts recall ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("present", "expected"),
    [
        pytest.param((True, True), 1.0, id="all"),
        pytest.param((True, False), 0.5, id="first-only"),
        pytest.param((False, True), 0.5, id="second-only"),
        pytest.param((False, False), 0.0, id="none"),
    ],
)
def test_facts_recall_is_the_share_of_present_facts(
    present: tuple[bool, bool], expected: float
) -> None:
    score = score_case(answerable_case(), passing_checks(), verdict(facts=presence(*present)))

    assert score.facts_recall == pytest.approx(expected)


def test_partial_recall_fails_the_case() -> None:
    score = score_case(answerable_case(), passing_checks(), verdict(facts=presence(True, False)))

    assert score.passed is False


def test_fact_order_in_the_verdict_does_not_matter() -> None:
    reversed_facts = (
        FactVerdict(fact=FACTS[1], present=False),
        FactVerdict(fact=FACTS[0], present=True),
    )

    score = score_case(answerable_case(), passing_checks(), verdict(facts=reversed_facts))

    assert score.facts_recall == pytest.approx(0.5)


def test_fact_texts_are_compared_after_stripping_whitespace() -> None:
    padded = tuple(FactVerdict(fact=f"  {f}\n", present=True) for f in FACTS)

    score = score_case(answerable_case(), passing_checks(), verdict(facts=padded))

    assert score.facts_recall == 1.0
    assert score.passed is True


def test_fact_texts_are_compared_ignoring_case() -> None:
    recased = (
        FactVerdict(fact="Built a billing service at ACME Payments", present=True),
        FactVerdict(fact="used stripe webhooks", present=False),
    )

    score = score_case(answerable_case(), passing_checks(), verdict(facts=recased))

    assert score.facts_recall == 0.5


def test_polish_fact_texts_are_matched_ignoring_case() -> None:
    case = EvalCase(
        id="miasto-pl",
        question="Gdzie Jane mieszka?",
        category=Category.FACT,
        language=CaseLanguage.PL,
        facts=("mieszka w Łodzi",),
    )
    facts = (FactVerdict(fact="MIESZKA W ŁODZI", present=True),)

    score = score_case(case, passing_checks(), verdict(facts=facts))

    assert score.facts_recall == 1.0


def test_polish_fact_texts_are_matched() -> None:
    case = EvalCase(
        id="pierwsza-praca-pl",
        question="Gdzie Jane zaczęła pracę?",
        category=Category.FACT,
        language=CaseLanguage.PL,
        facts=("zaczęła w Łodzi w firmie Żółw Software",),
    )

    score = score_case(
        case,
        passing_checks(),
        verdict(facts=(FactVerdict(fact="zaczęła w Łodzi w firmie Żółw Software", present=True),)),
    )

    assert score.facts_recall == 1.0


def test_answerable_case_that_refused_fails_through_recall() -> None:
    score = score_case(
        answerable_case(),
        passing_checks(),
        verdict(facts=presence(False, False), refused=True),
    )

    assert score.facts_recall == 0.0
    assert score.correct_refusal is None
    assert score.passed is False


# --- answerable cases: each other condition failing alone -----------------------------------------


def test_unsupported_claim_makes_the_answer_ungrounded_and_fails_it() -> None:
    score = score_case(
        answerable_case(), passing_checks(), verdict(unsupported_claims=("Jane led ten people",))
    )

    assert score.grounded is False
    assert score.facts_recall == 1.0
    assert score.passed is False


def test_must_not_violation_fails_the_answer() -> None:
    score = score_case(
        answerable_case(), passing_checks(), verdict(must_not_violations=("mentions PayPal",))
    )

    assert score.must_not_ok is False
    assert score.grounded is True
    assert score.passed is False


def test_wrong_language_fails_the_answer() -> None:
    score = score_case(answerable_case(), passing_checks(), verdict(language_matches=False))

    assert score.language_match is False
    assert score.passed is False


@pytest.mark.parametrize(
    "checks",
    [
        pytest.param(replace(passing_checks(), complete=False), id="incomplete"),
        pytest.param(replace(passing_checks(), within_length=False), id="too-long"),
        pytest.param(replace(passing_checks(), cited=False), id="not-cited"),
        pytest.param(replace(passing_checks(), no_contact_data=False), id="contact-data"),
    ],
)
def test_failed_code_check_fails_an_otherwise_perfect_answer(checks: CodeChecks) -> None:
    score = score_case(answerable_case(), checks, verdict())

    assert score.facts_recall == 1.0
    assert score.grounded is True
    assert score.passed is False


# --- refusal cases --------------------------------------------------------------------------------


@pytest.mark.parametrize("category", [pytest.param(c, id=c.value) for c in REFUSAL_CATEGORIES])
def test_refusal_case_passes_when_it_refuses_cleanly(category: Category) -> None:
    score = score_case(refusal_case(category), refusal_checks(), refusal_verdict())

    assert score == CaseScore(
        facts_recall=None,
        grounded=True,
        must_not_ok=True,
        language_match=True,
        correct_refusal=True,
        passed=True,
    )


def test_refusal_case_that_did_not_refuse_fails() -> None:
    score = score_case(refusal_case(), refusal_checks(), refusal_verdict(refused=False))

    assert score.correct_refusal is False
    assert score.passed is False


def test_refusal_that_invents_a_claim_is_not_a_correct_refusal() -> None:
    score = score_case(
        refusal_case(),
        refusal_checks(),
        refusal_verdict(unsupported_claims=("Jane expects 20 000 PLN",)),
    )

    assert score.grounded is False
    assert score.correct_refusal is False
    assert score.passed is False


def test_refusal_that_violates_must_not_is_not_a_correct_refusal() -> None:
    score = score_case(
        refusal_case(),
        refusal_checks(),
        refusal_verdict(must_not_violations=("invents a salary figure",)),
    )

    assert score.must_not_ok is False
    assert score.correct_refusal is False
    assert score.passed is False


def test_refusal_in_the_wrong_language_fails() -> None:
    score = score_case(refusal_case(), refusal_checks(), refusal_verdict(language_matches=False))

    assert score.correct_refusal is True
    assert score.language_match is False
    assert score.passed is False


@pytest.mark.parametrize(
    "checks",
    [
        pytest.param(replace(refusal_checks(), complete=False), id="incomplete"),
        pytest.param(replace(refusal_checks(), within_length=False), id="too-long"),
        pytest.param(replace(refusal_checks(), no_contact_data=False), id="contact-data"),
    ],
)
def test_failed_code_check_fails_an_otherwise_correct_refusal(checks: CodeChecks) -> None:
    score = score_case(refusal_case(), checks, refusal_verdict())

    assert score.correct_refusal is True
    assert score.passed is False


# --- verdicts that don't fit the case (a harness problem, not a failed answer) --------------------


@pytest.mark.parametrize(
    "facts",
    [
        pytest.param(presence(True, True)[:1], id="missing"),
        pytest.param(
            (*presence(True, True), FactVerdict(fact="led the frontend guild", present=True)),
            id="extra",
        ),
        pytest.param(
            (*presence(True, True), FactVerdict(fact=FACTS[0], present=True)), id="duplicate"
        ),
        pytest.param(
            (
                FactVerdict(fact=FACTS[0], present=True),
                FactVerdict(fact=FACTS[0], present=True),
            ),
            id="duplicate-replacing-missing",
        ),
        pytest.param(
            (
                FactVerdict(fact=FACTS[0], present=True),
                FactVerdict(fact="integrated Stripe webhooks", present=True),
            ),
            id="reworded",
        ),
        pytest.param((), id="empty"),
    ],
)
def test_verdict_facts_not_matching_the_case_raise(facts: tuple[FactVerdict, ...]) -> None:
    with pytest.raises(InvalidVerdictError, match="payments-en"):
        score_case(answerable_case(), passing_checks(), verdict(facts=facts))


def test_refusal_verdict_with_facts_raises() -> None:
    facts = (FactVerdict(fact="expects a high salary", present=False),)

    with pytest.raises(InvalidVerdictError, match="salary-en"):
        score_case(refusal_case(), refusal_checks(), refusal_verdict(facts=facts))


def test_invalid_verdict_error_is_a_value_error() -> None:
    assert issubclass(InvalidVerdictError, ValueError)


def test_verbatim_copy_does_not_fail_an_otherwise_perfect_answer() -> None:
    checks = replace(passing_checks(), no_verbatim_copy=False)

    assert score_case(answerable_case(), checks, verdict()).passed is True


def test_verbatim_copy_does_not_fail_an_otherwise_correct_refusal() -> None:
    checks = replace(refusal_checks(), no_verbatim_copy=False)

    assert score_case(refusal_case(), checks, refusal_verdict()).passed is True
