"""The answer-eval runner: asks every case, checks and judges the answers, keeps the cost capped.

The answerer and the judge are fakes, so nothing here touches a network or a database.
"""

from collections.abc import AsyncIterator, Callable, Sequence
from decimal import Decimal
from pathlib import Path

import pytest

from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
    Source,
)
from app.modules.evals import (
    AnswerSnapshot,
    CaseLanguage,
    Category,
    EvalCase,
    FactVerdict,
    JudgedPassage,
    JudgeInput,
    JudgeVerdict,
    build_judge_prompt,
    run_code_checks,
    score_case,
)
from app.modules.evals.config import EvalConfig, EvalConfigError
from app.modules.evals.costs import (
    CostCapError,
    answer_ceiling_usd,
    judge_ceiling_usd,
    run_ceiling_usd,
)
from app.modules.evals.port import Judged, JudgeFailed, JudgeOutcome, JudgeRequest
from app.modules.evals.providers.fake import FakeJudge
from app.modules.evals.runner import Answerer, CaseRun, RunResult, run_answer_eval
from app.modules.llm import LLMError, Usage, cost_usd
from app.modules.retrieval import SearchResult

ANSWER_MODEL = "claude-haiku-5-5"
JUDGE_MODEL = "claude-sonnet-5-5"

PAYMENTS = EvalCase(
    id="payments-en",
    question="Did Jane build anything with payments?",
    category=Category.FACT,
    language=CaseLanguage.EN,
    facts=("built a billing service at Acme Payments",),
)
SALARY = EvalCase(
    id="salary-en",
    question="What salary does Jane expect?",
    category=Category.UNKNOWN,
    language=CaseLanguage.EN,
    must_not=("invents a salary figure",),
)
EXPERIENCE_PL = EvalCase(
    id="doswiadczenie-pl",
    question="Ile lat doświadczenia ma Jane?",
    category=Category.BROAD,
    language=CaseLanguage.PL,
    facts=("pracuje jako programistka od 2019 roku",),
)
CASES = (PAYMENTS, SALARY, EXPERIENCE_PL)
CASES_BY_ID = {case.id: case for case in CASES}

RETRIEVED = (
    SearchResult(
        chunk_id=1,
        source="cv",
        document_path="cv.md",
        heading_path=("Experience", "Acme Payments"),
        content="Built a billing service at Acme Payments, handling Stripe webhooks.",
        score=0.82,
    ),
    SearchResult(
        chunk_id=2,
        source="cv",
        document_path="about.md",
        heading_path=(),
        content="Jane pracuje jako programistka od 2019 roku, głównie w Pythonie.",
        score=0.41,
        pinned=True,
    ),
)
SOURCE = Source(chunk_id=1, document_path="cv.md", heading_path=("Experience", "Acme Payments"))
ANSWER_USAGE = Usage(input_tokens=900, output_tokens=120)
ANSWER_COST = Decimal("0.0002")
JUDGE_USAGE = Usage(input_tokens=3000, output_tokens=400)


# --- fakes ----------------------------------------------------------------------------------------


class FakeClock:
    """Time moves only when a fake says so, so durations don't depend on how often it's read."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# A step of a scripted answer: an event to yield, or an exception to raise at that point
type Step = AnswerEvent | Exception


def answer_events(
    *,
    texts: Sequence[str] = ("Jane built a billing service ", "at Acme Payments."),
    cited: Sequence[str] = ("Built a billing service at Acme Payments",),
    model: str = ANSWER_MODEL,
    cost: Decimal = ANSWER_COST,
    stop_reason: str = "end_turn",
    max_cost: Decimal = Decimal("0.002"),
) -> list[Step]:
    events: list[Step] = [AnswerStarted(retrieved=RETRIEVED, max_cost_usd=max_cost)]
    for index, text in enumerate(texts):
        events.append(AnswerText(text=text))
        if index < len(cited):
            events.append(AnswerCitation(source=SOURCE, cited_text=cited[index]))
    events.append(
        AnswerDone(
            model=model,
            usage=ANSWER_USAGE,
            cost_usd=cost,
            stop_reason=stop_reason,
            sources=(SOURCE,) if cited else (),
        )
    )
    return events


def default_script(_question: str) -> Sequence[Step]:
    return answer_events()


class FakeAnswerer:
    """Plays a scripted answer per question and records the questions it was asked."""

    def __init__(
        self,
        script: Callable[[str], Sequence[Step]] | None = None,
        *,
        clock: FakeClock | None = None,
        seconds_per_answer: float = 0.0,
    ) -> None:
        self._script = script or default_script
        self._clock = clock
        self._seconds = seconds_per_answer
        self.questions: list[str] = []

    async def __call__(self, question: str) -> AsyncIterator[AnswerEvent]:
        self.questions.append(question)
        if self._clock is not None:
            self._clock.advance(self._seconds)
        for step in self._script(question):
            if isinstance(step, Exception):
                raise step
            yield step


def by_question(
    overrides: dict[str, Sequence[Step]], default: Sequence[Step] | None = None
) -> Callable[[str], Sequence[Step]]:
    fallback = answer_events() if default is None else default
    return lambda question: overrides.get(question, fallback)


def case_of(request: JudgeRequest) -> EvalCase:
    return CASES_BY_ID[request.key.rsplit("_r", 1)[0]]


def good_verdict(case: EvalCase) -> JudgeVerdict:
    return JudgeVerdict(
        reasoning="All expected facts are there.",
        facts=tuple(FactVerdict(fact=fact, present=True) for fact in case.facts),
        unsupported_claims=(),
        must_not_violations=(),
        refused=case.category not in {Category.FACT, Category.BROAD},
        language_matches=True,
    )


def judged(request: JudgeRequest) -> JudgeVerdict | JudgeOutcome:
    return good_verdict(case_of(request))


class SpyJudge:
    """A FakeJudge that also records each judge_all call."""

    def __init__(
        self,
        decide: Callable[[JudgeRequest], JudgeVerdict | JudgeOutcome] = judged,
        *,
        clock: FakeClock | None = None,
        seconds: float = 0.0,
    ) -> None:
        self._inner = FakeJudge(decide)
        self._clock = clock
        self._seconds = seconds
        self.calls: list[list[JudgeRequest]] = []

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        self.calls.append(list(requests))
        if self._clock is not None:
            self._clock.advance(self._seconds)
        return await self._inner.judge_all(requests)


def make_config(**overrides: object) -> EvalConfig:
    return EvalConfig.model_validate(
        {
            "dataset": Path("evals/answers.yaml"),
            "answer_model": ANSWER_MODEL,
            "judge_model": JUDGE_MODEL,
            **overrides,
        }
    )


async def run(
    config: EvalConfig | None = None,
    cases: Sequence[EvalCase] = CASES,
    *,
    answerer: FakeAnswerer | None = None,
    judge: SpyJudge | None = None,
    clock: FakeClock | None = None,
) -> RunResult:
    answer: Answerer = answerer if answerer is not None else FakeAnswerer()
    return await run_answer_eval(
        config if config is not None else make_config(),
        cases,
        answer=answer,
        judge=judge if judge is not None else SpyJudge(),
        clock=clock if clock is not None else FakeClock(),
    )


def run_of(result: RunResult, key: str) -> CaseRun:
    return next(r for r in result.runs if r.key == key)


# --- selection and the up-front cost cap ----------------------------------------------------------


async def test_runs_only_the_selected_cases() -> None:
    answerer = FakeAnswerer()

    result = await run(make_config(only=("salary-en",)), answerer=answerer)

    assert answerer.questions == [SALARY.question]
    assert [r.key for r in result.runs] == ["salary-en_r0"]


async def test_unknown_case_id_is_rejected_before_any_answer() -> None:
    answerer = FakeAnswerer()

    with pytest.raises(EvalConfigError):
        await run(make_config(only=("no-such-case",)), answerer=answerer)

    assert answerer.questions == []


async def test_run_over_its_cost_cap_is_refused_before_anything_is_paid() -> None:
    config = make_config(answer_model="claude-opus-5-5", reps=5, max_cost_usd=Decimal("0.50"))
    answerer = FakeAnswerer()
    judge = SpyJudge()

    with pytest.raises(CostCapError):
        await run(config, answerer=answerer, judge=judge)

    assert answerer.questions == []
    assert judge.calls == []


async def test_ceiling_is_that_of_the_selected_cases() -> None:
    config = make_config(only=("payments-en",), reps=2)

    result = await run(config)

    assert result.ceiling_usd == run_ceiling_usd(config, 1)


async def test_result_keeps_the_config() -> None:
    config = make_config(reps=2)

    result = await run(config)

    assert result.config == config


# --- asking ---------------------------------------------------------------------------------------


async def test_each_case_is_asked_reps_times_in_dataset_order() -> None:
    answerer = FakeAnswerer()

    await run(make_config(reps=2), answerer=answerer)

    assert answerer.questions == [
        PAYMENTS.question,
        PAYMENTS.question,
        SALARY.question,
        SALARY.question,
        EXPERIENCE_PL.question,
        EXPERIENCE_PL.question,
    ]


async def test_runs_are_keyed_by_case_id_and_rep_counted_from_zero() -> None:
    result = await run(make_config(reps=2))

    assert [r.key for r in result.runs] == [
        "payments-en_r0",
        "payments-en_r1",
        "salary-en_r0",
        "salary-en_r1",
        "doswiadczenie-pl_r0",
        "doswiadczenie-pl_r1",
    ]
    assert [(r.case, r.rep) for r in result.runs[:2]] == [(PAYMENTS, 0), (PAYMENTS, 1)]


async def test_answer_is_assembled_from_the_streamed_events() -> None:
    answerer = FakeAnswerer(
        lambda _q: answer_events(
            texts=("Jane zbudowała ", "system płatności ", "w Acme."),
            cited=("Built a billing service", "handling Stripe webhooks"),
            cost=Decimal("0.00042"),
            stop_reason="max_tokens",
        )
    )

    result = await run(make_config(only=("payments-en",)), answerer=answerer)

    answer = result.runs[0].answer
    assert answer is not None
    assert answer.text == "Jane zbudowała system płatności w Acme."
    assert answer.cited_texts == ("Built a billing service", "handling Stripe webhooks")
    assert answer.passages == RETRIEVED
    assert answer.stop_reason == "max_tokens"
    assert answer.model == ANSWER_MODEL
    assert answer.usage == ANSWER_USAGE
    assert answer.cost_usd == Decimal("0.00042")


async def test_answer_without_text_or_citations_is_empty() -> None:
    answerer = FakeAnswerer(lambda _q: answer_events(texts=(), cited=()))

    result = await run(make_config(only=("salary-en",)), answerer=answerer)

    answer = result.runs[0].answer
    assert answer is not None
    assert answer.text == ""
    assert answer.cited_texts == ()


async def test_code_checks_run_on_the_answer_and_retrieved_passages() -> None:
    result = await run(make_config(only=("payments-en",)))

    expected = run_code_checks(
        PAYMENTS,
        AnswerSnapshot(
            text="Jane built a billing service at Acme Payments.",
            stop_reason="end_turn",
            cited_texts=("Built a billing service at Acme Payments",),
            passages=tuple(r.content for r in RETRIEVED),
        ),
    )
    assert result.runs[0].checks == expected


# --- judging and scoring --------------------------------------------------------------------------


async def test_all_answers_are_judged_in_one_call_keyed_like_the_runs() -> None:
    judge = SpyJudge()

    result = await run(make_config(reps=2), judge=judge)

    assert len(judge.calls) == 1
    assert [request.key for request in judge.calls[0]] == [r.key for r in result.runs]


async def test_judge_prompt_holds_the_case_the_answer_and_titled_passages() -> None:
    judge = SpyJudge()

    await run(make_config(only=("doswiadczenie-pl",)), judge=judge)

    expected = build_judge_prompt(
        JudgeInput(
            case=EXPERIENCE_PL,
            answer="Jane built a billing service at Acme Payments.",
            passages=(
                JudgedPassage(
                    title="cv.md > Experience > Acme Payments", text=RETRIEVED[0].content
                ),
                JudgedPassage(title="about.md", text=RETRIEVED[1].content),
            ),
        )
    )
    assert judge.calls[0][0].prompt == expected


async def test_judged_run_is_scored_from_its_checks_and_verdict() -> None:
    result = await run(make_config(only=("payments-en",)))

    case_run = result.runs[0]
    assert case_run.checks is not None
    assert case_run.verdict == good_verdict(PAYMENTS)
    assert case_run.score == score_case(PAYMENTS, case_run.checks, good_verdict(PAYMENTS))
    assert case_run.error is None


async def test_judge_failure_leaves_the_run_unscored_with_its_reason() -> None:
    judge = SpyJudge(lambda r: JudgeFailed(key=r.key, reason="refusal"))

    result = await run(make_config(only=("payments-en",)), judge=judge)

    case_run = result.runs[0]
    assert case_run.verdict is None
    assert case_run.score is None
    assert case_run.error == "judge_refusal"


async def test_verdict_that_does_not_fit_the_case_is_kept_but_not_scored() -> None:
    wrong = good_verdict(PAYMENTS).model_copy(
        update={"facts": (FactVerdict(fact="led a team of five", present=True),)}
    )
    judge = SpyJudge(lambda _r: wrong)

    result = await run(make_config(only=("payments-en",)), judge=judge)

    case_run = result.runs[0]
    assert case_run.verdict == wrong
    assert case_run.score is None
    assert case_run.error == "invalid_verdict"


async def test_nothing_is_judged_when_every_answer_failed() -> None:
    answerer = FakeAnswerer(lambda _q: [LLMError("overloaded")])
    judge = SpyJudge()

    await run(answerer=answerer, judge=judge)

    assert judge.calls == []


# --- failed answers -------------------------------------------------------------------------------


async def test_failed_answer_is_recorded_and_the_other_cases_still_run() -> None:
    answerer = FakeAnswerer(by_question({PAYMENTS.question: [LLMError("overloaded")]}))

    result = await run(answerer=answerer)

    failed = run_of(result, "payments-en_r0")
    assert failed.answer is None
    assert failed.checks is None
    assert failed.error == "answer_failed: LLMError"
    assert run_of(result, "salary-en_r0").score is not None
    assert run_of(result, "doswiadczenie-pl_r0").score is not None


async def test_any_exception_from_the_answerer_fails_only_that_run() -> None:
    class QuestionRejectedError(Exception):
        pass

    answerer = FakeAnswerer(by_question({SALARY.question: [QuestionRejectedError("too long")]}))

    result = await run(answerer=answerer)

    assert run_of(result, "salary-en_r0").error == "answer_failed: QuestionRejectedError"
    assert run_of(result, "payments-en_r0").error is None


async def test_failed_answer_is_not_sent_to_the_judge() -> None:
    answerer = FakeAnswerer(by_question({PAYMENTS.question: [LLMError("overloaded")]}))
    judge = SpyJudge()

    await run(answerer=answerer, judge=judge)

    assert [r.key for r in judge.calls[0]] == ["salary-en_r0", "doswiadczenie-pl_r0"]


async def test_answer_failing_mid_stream_costs_its_request_ceiling() -> None:
    started = AnswerStarted(retrieved=RETRIEVED, max_cost_usd=Decimal("0.003"))
    mid_stream: list[Step] = [started, AnswerText(text="Jane "), LLMError("connection reset")]
    answerer = FakeAnswerer(lambda _q: mid_stream)

    result = await run(make_config(only=("payments-en",)), answerer=answerer)

    assert result.runs[0].error == "answer_failed: LLMError"
    assert result.runs[0].answer_cost_usd == Decimal("0.003")
    assert result.spent_usd == Decimal("0.003")


async def test_answer_failing_before_it_started_costs_nothing() -> None:
    answerer = FakeAnswerer(lambda _q: [LLMError("rate limited")])

    result = await run(make_config(only=("payments-en",)), answerer=answerer)

    assert result.runs[0].answer_cost_usd == Decimal(0)
    assert result.spent_usd == Decimal(0)


async def test_answer_from_another_model_is_not_judged() -> None:
    other = answer_events(model="claude-sonnet-5-5", cost=Decimal("0.004"))
    answerer = FakeAnswerer(by_question({PAYMENTS.question: other}))
    judge = SpyJudge()

    result = await run(answerer=answerer, judge=judge)

    mismatched = run_of(result, "payments-en_r0")
    assert mismatched.error == "model_mismatch"
    assert mismatched.score is None
    assert "payments-en_r0" not in [r.key for r in judge.calls[0]]
    assert mismatched.answer_cost_usd == Decimal("0.004")


async def test_answer_from_a_dated_snapshot_of_the_model_is_judged() -> None:
    answerer = FakeAnswerer(lambda _q: answer_events(model=f"{ANSWER_MODEL}-20261101"))

    result = await run(make_config(only=("payments-en",)), answerer=answerer)

    assert result.runs[0].error is None
    assert result.runs[0].score is not None


# --- costs ----------------------------------------------------------------------------------------


async def test_answer_cost_is_what_the_answer_reported() -> None:
    answerer = FakeAnswerer(lambda _q: answer_events(cost=Decimal("0.00123")))

    result = await run(make_config(only=("payments-en",)), answerer=answerer)

    assert result.runs[0].answer_cost_usd == Decimal("0.00123")


async def test_judge_cost_is_priced_from_the_judge_model_and_batch_flag() -> None:
    judge = SpyJudge(
        lambda r: Judged(
            key=r.key,
            verdict=good_verdict(case_of(r)),
            model="claude-sonnet-5-5-20261101",
            usage=JUDGE_USAGE,
            batch=True,
        )
    )

    result = await run(make_config(only=("payments-en",)), judge=judge)

    assert result.runs[0].judge_cost_usd == cost_usd(JUDGE_MODEL, JUDGE_USAGE, batch=True)
    assert result.runs[0].cached is False


async def test_billed_judge_failure_still_costs() -> None:
    judge = SpyJudge(
        lambda r: JudgeFailed(key=r.key, reason="max_tokens", usage=JUDGE_USAGE, batch=False)
    )

    result = await run(make_config(only=("payments-en",)), judge=judge)

    assert result.runs[0].judge_cost_usd == cost_usd(JUDGE_MODEL, JUDGE_USAGE, batch=False)


async def test_judge_failure_without_usage_costs_nothing() -> None:
    judge = SpyJudge(lambda r: JudgeFailed(key=r.key, reason="expired"))

    result = await run(make_config(only=("payments-en",)), judge=judge)

    assert result.runs[0].judge_cost_usd == Decimal(0)


async def test_cached_verdict_costs_nothing_and_is_marked_cached() -> None:
    judge = SpyJudge(
        lambda r: Judged(
            key=r.key,
            verdict=good_verdict(case_of(r)),
            model=JUDGE_MODEL,
            usage=JUDGE_USAGE,
            batch=True,
            cached=True,
        )
    )

    result = await run(make_config(only=("payments-en",)), judge=judge)

    assert result.runs[0].judge_cost_usd == Decimal(0)
    assert result.runs[0].cached is True


async def test_spent_is_the_sum_of_answer_and_judge_costs() -> None:
    answerer = FakeAnswerer(lambda _q: answer_events(cost=Decimal("0.001")))
    judge = SpyJudge(
        lambda r: Judged(
            key=r.key,
            verdict=good_verdict(case_of(r)),
            model=JUDGE_MODEL,
            usage=JUDGE_USAGE,
            batch=True,
        )
    )

    result = await run(answerer=answerer, judge=judge)

    per_verdict = cost_usd(JUDGE_MODEL, JUDGE_USAGE, batch=True)
    assert result.spent_usd == 3 * Decimal("0.001") + 3 * per_verdict
    assert result.spent_usd == sum(
        (r.answer_cost_usd + r.judge_cost_usd for r in result.runs), Decimal(0)
    )


async def test_run_within_its_cap_is_not_stopped() -> None:
    result = await run()

    assert result.stopped_by_cost_cap is False
    assert all(r.error is None for r in result.runs)


# --- the running cost cap -------------------------------------------------------------------------


async def test_answers_stop_once_the_next_one_could_exceed_the_cap() -> None:
    # The ceiling (3 cases) fits the cap, but the first answer really costs 0.199 of 0.20:
    # 0.199 + one answer's ceiling is over it
    config = make_config(max_cost_usd=Decimal("0.20"))
    answerer = FakeAnswerer(lambda _q: answer_events(cost=Decimal("0.199")))
    assert Decimal("0.199") + answer_ceiling_usd(ANSWER_MODEL) > config.max_cost_usd

    result = await run(config, answerer=answerer)

    assert answerer.questions == [PAYMENTS.question]
    assert [(r.key, r.error, r.answer) for r in result.runs[1:]] == [
        ("salary-en_r0", "cost_cap", None),
        ("doswiadczenie-pl_r0", "cost_cap", None),
    ]
    assert result.stopped_by_cost_cap is True


async def test_judge_is_not_called_when_its_ceiling_could_exceed_the_cap() -> None:
    # Two answers at 0.07 fit the 0.20 cap; their two verdicts' ceiling on top does not
    config = make_config(only=("payments-en", "salary-en"), max_cost_usd=Decimal("0.20"))
    answerer = FakeAnswerer(lambda _q: answer_events(cost=Decimal("0.07")))
    judge = SpyJudge()
    ceiling = 2 * judge_ceiling_usd(JUDGE_MODEL, batch=config.use_batch)
    assert Decimal("0.14") + ceiling > config.max_cost_usd

    result = await run(config, answerer=answerer, judge=judge)

    assert judge.calls == []
    assert [r.error for r in result.runs] == ["cost_cap", "cost_cap"]
    assert all(r.answer is not None and r.checks is not None for r in result.runs)
    assert result.stopped_by_cost_cap is True
    assert result.spent_usd == Decimal("0.14")


# --- timing ---------------------------------------------------------------------------------------


async def test_durations_are_measured_with_the_injected_clock() -> None:
    # The fakes move the clock (0.25 s per answer, 2 s for judging), so the durations don't
    # depend on how many times the runner reads it
    clock = FakeClock()
    answerer = FakeAnswerer(clock=clock, seconds_per_answer=0.25)
    judge = SpyJudge(clock=clock, seconds=2.0)

    result = await run(
        make_config(only=("payments-en", "salary-en")),
        answerer=answerer,
        judge=judge,
        clock=clock,
    )

    assert [r.answer.duration_ms for r in result.runs if r.answer is not None] == [250, 250]
    assert result.duration_ms == 2500
