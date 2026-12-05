"""One answer-eval run: ask every case, check and judge the answers, score them, cap the cost.

A pipeline of phases (answers → code checks → one judge call → scores), each feeding the next.
The answerer and the judge come from outside (ports), so the whole run is tested on fakes; the
CLI plugs in ask() and the recording, caching judge.

A failure of one case is a value in its result, never an exception that stops the run: a case
the harness couldn't finish (API error, cost cap) is reported apart and doesn't count as a
failed answer. Only CostCapError up front stops it, when there is nothing to run yet.
"""

import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Protocol

from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
)
from app.modules.evals.checks import AnswerSnapshot, CodeChecks, run_code_checks
from app.modules.evals.config import EvalConfig, select_cases
from app.modules.evals.costs import (
    RunBudget,
    answer_ceiling_usd,
    check_affordable,
    judge_ceiling_usd,
)
from app.modules.evals.dataset import EvalCase
from app.modules.evals.judge import JudgedPassage, JudgeInput, JudgeVerdict, build_judge_prompt
from app.modules.evals.port import Judge, Judged, JudgeOutcome, JudgeRequest
from app.modules.evals.scoring import CaseScore, InvalidVerdictError, score_case
from app.modules.llm import Usage, cost_usd
from app.modules.retrieval import SearchResult

COST_CAP = "cost_cap"


class Answerer(Protocol):
    """Asks the assistant one question; the CLI binds ask() with the eval's model and origin."""

    def __call__(self, question: str) -> AsyncIterator[AnswerEvent]: ...


@dataclass(frozen=True)
class EvalAnswer:
    text: str
    stop_reason: str
    cited_texts: tuple[str, ...]
    passages: tuple[SearchResult, ...]  # every chunk sent to the model
    model: str
    usage: Usage
    cost_usd: Decimal
    duration_ms: int


@dataclass(frozen=True)
class CaseRun:
    """One case asked once (rep counts from 0), and everything that came of it."""

    case: EvalCase
    rep: int
    key: str
    answer: EvalAnswer | None
    checks: CodeChecks | None
    verdict: JudgeVerdict | None
    score: CaseScore | None
    error: str | None  # why the harness couldn't finish it; None when it was scored
    answer_cost_usd: Decimal
    judge_cost_usd: Decimal
    cached: bool  # the verdict came from the cache


@dataclass(frozen=True)
class RunResult:
    config: EvalConfig
    runs: tuple[CaseRun, ...]
    ceiling_usd: Decimal  # the worst case, checked before the run
    spent_usd: Decimal  # what it actually cost
    stopped_by_cost_cap: bool
    duration_ms: int


@dataclass
class _Progress:
    """A CaseRun while the run fills it in, phase by phase."""

    case: EvalCase
    rep: int
    answer: EvalAnswer | None = None
    checks: CodeChecks | None = None
    verdict: JudgeVerdict | None = None
    score: CaseScore | None = None
    error: str | None = None
    answer_cost_usd: Decimal = field(default_factory=Decimal)
    judge_cost_usd: Decimal = field(default_factory=Decimal)
    cached: bool = False

    @property
    def key(self) -> str:
        # Letters, digits, "-" and "_" only: it is the Batches API's custom_id
        return f"{self.case.id}_r{self.rep}"

    def freeze(self) -> CaseRun:
        return CaseRun(
            case=self.case,
            rep=self.rep,
            key=self.key,
            answer=self.answer,
            checks=self.checks,
            verdict=self.verdict,
            score=self.score,
            error=self.error,
            answer_cost_usd=self.answer_cost_usd,
            judge_cost_usd=self.judge_cost_usd,
            cached=self.cached,
        )


async def run_answer_eval(
    config: EvalConfig,
    cases: Sequence[EvalCase],
    *,
    answer: Answerer,
    judge: Judge,
    clock: Callable[[], float] = time.perf_counter,
) -> RunResult:
    """Run the selected cases `config.reps` times each; raises CostCapError before anything is
    paid if even the worst case is over the cap."""
    started = clock()
    selected = select_cases(cases, config.only)
    ceiling = check_affordable(config, len(selected))
    budget = RunBudget(config.max_cost_usd)
    runs = [_Progress(case, rep) for case in selected for rep in range(config.reps)]

    stopped = await _answer_all(runs, config, answer, budget, clock)
    stopped = await _judge_all(runs, config, judge, budget) or stopped

    return RunResult(
        config=config,
        runs=tuple(run.freeze() for run in runs),
        ceiling_usd=ceiling,
        spent_usd=budget.spent_usd,
        stopped_by_cost_cap=stopped,
        duration_ms=_ms(clock() - started),
    )


async def _answer_all(
    runs: Sequence[_Progress],
    config: EvalConfig,
    answer: Answerer,
    budget: RunBudget,
    clock: Callable[[], float],
) -> bool:
    """Ask every run's question, one at a time; True if the cost cap stopped it."""
    # One at a time: ~30 short answers take a minute or two, and the cap stays exact
    ceiling = answer_ceiling_usd(config.answer_model)
    stopped = False
    for run in runs:
        if stopped or not budget.can_afford(ceiling):
            run.error, stopped = COST_CAP, True
            continue
        await _answer_one(run, config, answer, clock)
        budget.add(run.answer_cost_usd)
        if run.answer is not None:
            run.checks = run_code_checks(run.case, _snapshot(run.answer))
    return stopped


async def _answer_one(
    run: _Progress, config: EvalConfig, answer: Answerer, clock: Callable[[], float]
) -> None:
    started_at = clock()
    started: AnswerStarted | None = None
    texts: list[str] = []
    cited: list[str] = []
    done: AnswerDone | None = None
    try:
        async for event in answer(run.case.question):
            match event:
                case AnswerStarted():
                    started = event
                case AnswerText():
                    texts.append(event.text)
                case AnswerCitation():
                    cited.append(event.cited_text)
                case AnswerDone():
                    done = event
    except Exception as error:  # any failure is this case's, not the run's
        run.error = f"answer_failed: {type(error).__name__}"
        # Once the request was built it may have been billed: count its ceiling, like telemetry
        run.answer_cost_usd = started.max_cost_usd if started is not None else Decimal(0)
        return
    if done is None:
        run.error = "answer_failed: incomplete"
        run.answer_cost_usd = started.max_cost_usd if started is not None else Decimal(0)
        return
    run.answer = EvalAnswer(
        text="".join(texts),
        stop_reason=done.stop_reason,
        cited_texts=tuple(cited),
        passages=started.retrieved if started is not None else (),
        model=done.model,
        usage=done.usage,
        cost_usd=done.cost_usd,
        duration_ms=_ms(clock() - started_at),
    )
    run.answer_cost_usd = done.cost_usd
    # A settings override that didn't take would make the comparison meaningless
    if not done.model.startswith(config.answer_model):
        run.error = "model_mismatch"


async def _judge_all(
    runs: Sequence[_Progress], config: EvalConfig, judge: Judge, budget: RunBudget
) -> bool:
    """Judge every answered run in one call (one batch); True if the cost cap stopped it."""
    # Answered and checked, with no error: the only runs worth paying a judge for
    to_judge = [
        (run, run.answer, run.checks)
        for run in runs
        if run.answer is not None and run.checks is not None and run.error is None
    ]
    if not to_judge:
        return False
    if not budget.can_afford(
        len(to_judge) * judge_ceiling_usd(config.judge_model, batch=config.use_batch)
    ):
        for run, _, _ in to_judge:
            run.error = COST_CAP
        return True

    requests = [_judge_request(run.key, run.case, answer) for run, answer, _ in to_judge]
    outcomes = await judge.judge_all(requests)
    by_key = {outcome.key: outcome for outcome in outcomes}
    for run, _, checks in to_judge:
        outcome = by_key.get(run.key)
        if outcome is None:
            run.error = "judge_missing"
            continue
        run.judge_cost_usd = _judge_cost(outcome, config)
        budget.add(run.judge_cost_usd)
        if not isinstance(outcome, Judged):
            run.error = f"judge_{outcome.reason}"
            continue
        run.verdict, run.cached = outcome.verdict, outcome.cached
        try:
            run.score = score_case(run.case, checks, outcome.verdict)
        except InvalidVerdictError:
            run.error = "invalid_verdict"
    return False


def _judge_request(key: str, case: EvalCase, answer: EvalAnswer) -> JudgeRequest:
    passages = tuple(
        JudgedPassage(title=" > ".join((p.document_path, *p.heading_path)), text=p.content)
        for p in answer.passages
    )
    item = JudgeInput(case=case, answer=answer.text, passages=passages)
    return JudgeRequest(key=key, prompt=build_judge_prompt(item))


def _judge_cost(outcome: JudgeOutcome, config: EvalConfig) -> Decimal:
    """Priced from the configured judge model: a reply may name a dated snapshot the price
    list doesn't know. A cached verdict was paid for by an earlier run."""
    if isinstance(outcome, Judged) and outcome.cached:
        return Decimal(0)
    if outcome.usage is None:
        return Decimal(0)
    return cost_usd(config.judge_model, outcome.usage, batch=outcome.batch)


def _snapshot(answer: EvalAnswer) -> AnswerSnapshot:
    return AnswerSnapshot(
        text=answer.text,
        stop_reason=answer.stop_reason,
        cited_texts=answer.cited_texts,
        passages=tuple(passage.content for passage in answer.passages),
    )


def _ms(seconds: float) -> int:
    return round(seconds * 1000)
