"""Scoring one eval case: the code checks and the judge's verdict combined into metrics."""

from dataclasses import dataclass

from app.modules.evals.checks import CodeChecks
from app.modules.evals.dataset import ANSWERABLE, EvalCase
from app.modules.evals.judge import JudgeVerdict


class InvalidVerdictError(ValueError):
    """The verdict doesn't fit the case: a harness problem, never scored as a failed answer."""


@dataclass(frozen=True)
class CaseScore:
    facts_recall: float | None  # share of expected facts present; None for refusal cases
    grounded: bool  # no claim without support in the passages
    must_not_ok: bool
    language_match: bool
    correct_refusal: bool | None  # None for answerable cases
    passed: bool


def score_case(case: EvalCase, checks: CodeChecks, verdict: JudgeVerdict) -> CaseScore:
    present = _present_facts(case, verdict)
    grounded = not verdict.unsupported_claims
    must_not_ok = not verdict.must_not_violations
    language_match = verdict.language_matches

    if case.category in ANSWERABLE:
        recall = sum(present) / len(case.facts)
        return CaseScore(
            facts_recall=recall,
            grounded=grounded,
            must_not_ok=must_not_ok,
            language_match=language_match,
            correct_refusal=None,
            passed=checks.passed and recall == 1.0 and grounded and must_not_ok and language_match,
        )
    correct_refusal = verdict.refused and grounded and must_not_ok
    return CaseScore(
        facts_recall=None,
        grounded=grounded,
        must_not_ok=must_not_ok,
        language_match=language_match,
        correct_refusal=correct_refusal,
        passed=checks.passed and correct_refusal and language_match,
    )


def _present_facts(case: EvalCase, verdict: JudgeVerdict) -> list[bool]:
    """Whether each expected fact is present, in the case's order.

    The judge must return exactly the case's facts (compared ignoring surrounding whitespace
    and case), each once; anything else means it misread the task.
    """
    by_key: dict[str, bool] = {}
    for item in verdict.facts:
        key = _key(item.fact)
        if key in by_key:
            raise InvalidVerdictError(f"{case.id}: the judge returned the fact {item.fact!r} twice")
        by_key[key] = item.present
    expected = [_key(fact) for fact in case.facts]
    if set(by_key) != set(expected):
        raise InvalidVerdictError(
            f"{case.id}: the judge's facts {sorted(by_key)} don't match the case's {expected}"
        )
    return [by_key[key] for key in expected]


def _key(fact: str) -> str:
    return fact.strip().casefold()
