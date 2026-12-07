"""What one eval run measured: the numbers (summarize), why each failed case failed
(failure_reasons) and a markdown report built from both (render_report).

Pure functions of a RunResult. The numbers are kept apart from their presentation, so the
admin panel can show the same RunSummary as HTML later.
"""

import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from app.modules.evals.checks import length_limits
from app.modules.evals.dataset import Category
from app.modules.evals.runner import CaseRun, RunResult

# 95% confidence
_Z = 1.96
# Enough to see what went wrong; the full answer is in results.jsonl
MAX_QUOTED_CHARS = 600
# An en dash: between the ends of a range, and in place of a value that is missing
_DASH = "\u2013"
CHECK_NAMES: tuple[str, ...] = ("cut_off", "too_long", "no_citation", "contact_data", "copied")
# Counted and shown, but they don't fail a case
NOT_SCORED_CHECKS = frozenset({"copied"})


@dataclass(frozen=True)
class CategorySummary:
    scored: int
    passed: int
    pass_rate: float | None


@dataclass(frozen=True)
class RunSummary:
    total: int
    scored: int
    passed: int
    errors: int  # runs the harness couldn't finish: neither passed nor failed
    pass_rate: float | None
    pass_rate_interval: tuple[float, float] | None
    by_category: dict[Category, CategorySummary]
    mean_facts_recall: float | None
    grounded_rate: float | None
    must_not_ok_rate: float | None
    language_match_rate: float | None
    correct_refusal_rate: float | None
    check_failures: dict[str, int]
    answer_cost_usd: Decimal
    judge_cost_usd: Decimal
    total_cost_usd: Decimal
    ceiling_usd: Decimal
    cap_usd: Decimal
    cached_verdicts: int
    median_answer_ms: int | None
    max_answer_ms: int | None
    mean_output_tokens: float | None
    flaky_cases: tuple[str, ...]  # passed in some reps and failed in others


def summarize(result: RunResult) -> RunSummary:
    runs = result.runs
    scores = [run.score for run in runs if run.score is not None]
    passed = sum(score.passed for score in scores)
    answers = [run.answer for run in runs if run.answer is not None]
    durations = [answer.duration_ms for answer in answers]
    return RunSummary(
        total=len(runs),
        scored=len(scores),
        passed=passed,
        errors=len(runs) - len(scores),
        pass_rate=_rate(passed, len(scores)),
        pass_rate_interval=wilson_interval(passed, len(scores)),
        by_category=_by_category(runs),
        mean_facts_recall=_mean(s.facts_recall for s in scores if s.facts_recall is not None),
        grounded_rate=_share(s.grounded for s in scores),
        must_not_ok_rate=_share(s.must_not_ok for s in scores),
        language_match_rate=_share(s.language_match for s in scores),
        correct_refusal_rate=_share(
            s.correct_refusal for s in scores if s.correct_refusal is not None
        ),
        check_failures=_check_failures(runs),
        answer_cost_usd=sum((run.answer_cost_usd for run in runs), Decimal(0)),
        judge_cost_usd=sum((run.judge_cost_usd for run in runs), Decimal(0)),
        total_cost_usd=result.spent_usd,
        ceiling_usd=result.ceiling_usd,
        cap_usd=result.config.max_cost_usd,
        cached_verdicts=sum(run.cached for run in runs),
        median_answer_ms=round(statistics.median(durations)) if durations else None,
        max_answer_ms=max(durations, default=None),
        mean_output_tokens=_mean(answer.usage.output_tokens for answer in answers),
        flaky_cases=_flaky_cases(runs),
    )


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    """The 95% Wilson score interval of a pass rate.

    Unlike the textbook p +- z*sqrt(p(1-p)/n), it stays meaningful for few cases and at 0% or
    100%: 10 passes out of 10 give 72-100%, not a certain 100%.
    """
    if total == 0:
        return None
    p = successes / total
    z2 = _Z * _Z
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    half = _Z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def failure_reasons(run: CaseRun) -> list[str]:
    """Why a scored run failed, one line per problem; empty when it passed or wasn't scored
    (a harness error is reported apart, it says nothing about the answer)."""
    score, checks, verdict = run.score, run.checks, run.verdict
    if score is None or score.passed or checks is None or verdict is None:
        return []
    reasons: list[str] = []
    if not checks.complete:
        reasons.append("cut off")
    max_words, max_bullets = length_limits(run.case.category)
    if checks.words > max_words:
        reasons.append(f"too long: {checks.words} words")
    if checks.bullets > max_bullets:
        reasons.append(f"too many bullets: {checks.bullets}")
    if checks.cited is False:
        reasons.append("no citation")
    if not checks.no_contact_data:
        reasons.append("contact data")
    reasons += [f"missing fact: {fact.fact}" for fact in verdict.facts if not fact.present]
    reasons += [f"unsupported claim: {claim}" for claim in verdict.unsupported_claims]
    reasons += [f"must_not: {violation}" for violation in verdict.must_not_violations]
    # A refusal that went wrong in another way is explained by the lines above
    if score.correct_refusal is False and not verdict.refused:
        reasons.append("did not refuse")
    if not score.language_match:
        reasons.append("wrong language")
    return reasons


def render_report(result: RunResult, *, generated_at: datetime) -> str:
    """The run as markdown. Answers are model output: always quoted, so their own markdown
    (a heading, a table) can never pose as part of the report."""
    summary = summarize(result)
    config = result.config
    lines = [
        f"# Answer eval: {config.dataset.name}",
        "",
        f"- Answers: {config.answer_model}, effort {config.answer_effort or 'default'}",
        f"- Judge: {config.judge_model}, effort {config.judge_effort},"
        f" {'batch' if config.use_batch else 'direct'}",
        f"- Reps: {config.reps}",
        f"- Generated: {generated_at:%Y-%m-%d %H:%M}",
        "",
        "## Summary",
        "",
        _pass_line(summary),
    ]
    if summary.errors:
        lines.append(f"{summary.errors} not scored because of harness errors (listed below).")
    if result.stopped_by_cost_cap:
        lines.append(
            f"**Stopped by the cost cap** of ${config.max_cost_usd}: some cases didn't run."
        )
    lines += ["", *_category_table(summary), "", *_metrics_table(summary)]
    lines += ["", "## Code checks", "", *_checks_table(summary)]
    lines += ["", "## Cost and time", "", *_cost_lines(summary)]
    lines += ["", "## Failed", "", *_failed(result.runs)]
    lines += ["", "## Harness errors", "", *_errors(result.runs)]
    if summary.flaky_cases:
        lines += ["", "## Flaky cases", ""]
        lines += [f"- {case_id}" for case_id in summary.flaky_cases]
    return "\n".join(lines) + "\n"


# --- summarize helpers ----------------------------------------------------------------------------


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _share(flags: Iterable[bool]) -> float | None:
    values = list(flags)
    return _rate(sum(values), len(values))


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None


def _by_category(runs: Sequence[CaseRun]) -> dict[Category, CategorySummary]:
    summaries: dict[Category, CategorySummary] = {}
    for category in dict.fromkeys(run.case.category for run in runs):
        scores = [r.score for r in runs if r.case.category is category and r.score is not None]
        passed = sum(score.passed for score in scores)
        summaries[category] = CategorySummary(
            scored=len(scores), passed=passed, pass_rate=_rate(passed, len(scores))
        )
    return summaries


def _check_failures(runs: Sequence[CaseRun]) -> dict[str, int]:
    failures = dict.fromkeys(CHECK_NAMES, 0)
    for checks in (run.checks for run in runs if run.checks is not None):
        failures["cut_off"] += not checks.complete
        failures["too_long"] += not checks.within_length
        failures["no_citation"] += checks.cited is False
        failures["contact_data"] += not checks.no_contact_data
        failures["copied"] += not checks.no_verbatim_copy
    return failures


def _flaky_cases(runs: Sequence[CaseRun]) -> tuple[str, ...]:
    outcomes: dict[str, set[bool]] = {}
    for run in runs:
        if run.score is not None:
            outcomes.setdefault(run.case.id, set()).add(run.score.passed)
    return tuple(case_id for case_id, seen in outcomes.items() if len(seen) == 2)


# --- render helpers -------------------------------------------------------------------------------


def _percent(rate: float | None) -> str:
    return _DASH if rate is None else f"{round(rate * 100)}%"


def _pass_line(summary: RunSummary) -> str:
    if summary.pass_rate is None or summary.pass_rate_interval is None:
        return "**Nothing was scored.**"
    low, high = summary.pass_rate_interval
    return (
        f"**Passed {summary.passed}/{summary.scored}: {_percent(summary.pass_rate)}**"
        f" ({round(low * 100)}{_DASH}{round(high * 100)}%) at 95% confidence"
    )


def _category_table(summary: RunSummary) -> list[str]:
    rows = ["| Category | Passed | Rate |", "|---|---|---|"]
    rows += [
        f"| {category.value} | {item.passed}/{item.scored} | {_percent(item.pass_rate)} |"
        for category, item in summary.by_category.items()
    ]
    return rows


def _metrics_table(summary: RunSummary) -> list[str]:
    recall = summary.mean_facts_recall
    return [
        "| Metric | Value |",
        "|---|---|",
        f"| Mean facts recall | {_DASH if recall is None else f'{recall:.2f}'} |",
        f"| No unsupported claims | {_percent(summary.grounded_rate)} |",
        f"| No must-not violations | {_percent(summary.must_not_ok_rate)} |",
        f"| Answered in the question's language | {_percent(summary.language_match_rate)} |",
        f"| Correct refusals | {_percent(summary.correct_refusal_rate)} |",
    ]


def _checks_table(summary: RunSummary) -> list[str]:
    rows = ["| Check | Failed |", "|---|---|"]
    rows += [
        f"| {_check_label(name)} | {count} |" for name, count in summary.check_failures.items()
    ]
    return rows


def _check_label(name: str) -> str:
    label = name.replace("_", " ")
    return f"{label} (not scored)" if name in NOT_SCORED_CHECKS else label


def _cost_lines(summary: RunSummary) -> list[str]:
    tokens = summary.mean_output_tokens
    return [
        f"- Cost: ${summary.total_cost_usd:.4f} (answers ${summary.answer_cost_usd:.4f},"
        f" judge ${summary.judge_cost_usd:.4f}); ceiling ${summary.ceiling_usd:.2f},"
        f" cap ${summary.cap_usd}",
        f"- Verdicts from the cache: {summary.cached_verdicts}",
        f"- Answer time: median {_ms(summary.median_answer_ms)}, max {_ms(summary.max_answer_ms)}",
        f"- Mean output tokens: {_DASH if tokens is None else round(tokens)}",
    ]


def _ms(value: int | None) -> str:
    return _DASH if value is None else f"{value} ms"


def _failed(runs: Sequence[CaseRun]) -> list[str]:
    failed = [run for run in runs if run.score is not None and not run.score.passed]
    if not failed:
        return ["None."]
    lines: list[str] = []
    for run in failed:
        lines += [
            f"### {run.key} ({run.case.category.value})",
            "",
            f"Question: {run.case.question}",
            "",
        ]
        lines += [f"- {_inert(' '.join(reason.split()))}" for reason in failure_reasons(run)]
        if run.answer is not None:
            lines += ["", *_quote(run.answer.text)]
        lines.append("")
    return lines


def _quote(text: str) -> list[str]:
    if len(text) > MAX_QUOTED_CHARS:
        text = text[:MAX_QUOTED_CHARS] + "…"
    return [f"> {line}".rstrip() for line in _inert(text).splitlines() or [""]]


def _inert(text: str) -> str:
    """Model output (answers, the judge's reasons) is untrusted: no image or HTML tag a
    markdown previewer would load."""
    return text.replace("![", "!\\[").replace("<", "&lt;")


def _errors(runs: Sequence[CaseRun]) -> list[str]:
    errors = [run for run in runs if run.score is None]
    return [f"- {run.key}: {_inert(str(run.error))}" for run in errors] or ["None."]
