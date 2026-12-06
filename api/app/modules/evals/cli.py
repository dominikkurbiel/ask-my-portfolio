"""Run the answer eval from the terminal: `uv run poe eval-answers [flags]`.

The composition root of an eval run: the only place that builds the real things (database,
embedder, Anthropic clients) and wires them into the runner. It asks before spending, and
writes everything a run measured into its own folder under evals/runs/ (git-ignored: with the
private dataset it holds answers about the real CV).
"""

import argparse
import asyncio
import dataclasses
import json
import logging
import sys
import time
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import REPO_ROOT, Settings, get_settings
from app.db import create_engine
from app.modules.answering import AnswerDone, AnswerEvent, load_owner_rules
from app.modules.assistant import AssistantDependencies, ask
from app.modules.embeddings import create_embedder
from app.modules.evals.caching import CachingJudge
from app.modules.evals.config import EvalConfig, EvalConfigError, select_cases
from app.modules.evals.costs import CostCapError, check_affordable
from app.modules.evals.dataset import DatasetError, EvalCase, load_dataset
from app.modules.evals.port import Judge, JudgeOutcome, JudgeRequest
from app.modules.evals.providers.anthropic import AnthropicBatchJudge, AnthropicJudge
from app.modules.evals.providers.jsonl import JsonlVerdictStore
from app.modules.evals.recording import RecordingJudge
from app.modules.evals.report import render_report, summarize
from app.modules.evals.runner import Answerer, CaseRun, RunResult, run_answer_eval
from app.modules.guardrails import RuntimeSettings, load_runtime_settings
from app.modules.llm import LLMConfigurationError, create_llm_provider
from app.modules.telemetry import RequestOrigin

EVALS_DIR = REPO_ROOT / "evals"
DEFAULT_DATASET = EVALS_DIR / "private" / "answers.yaml"
RUNS_DIR = EVALS_DIR / "runs"
VERDICT_CACHE = RUNS_DIR / "verdict-cache.jsonl"
# The public dataset asks about the sample content, the private one about the real content
PUBLIC_DATASET_SUFFIX = ".example.yaml"
PUBLIC_CONTENT_DIR = "content.example"
# A judge reply can take longer than a visitor's answer; nobody is waiting on it
JUDGE_TIMEOUT_SECONDS = 120.0
JUDGE_MAX_RETRIES = 2

type Write = Callable[[str], None]
type Confirm = Callable[[str], bool]


# --- configuration --------------------------------------------------------------------------------


def parse_config(argv: Sequence[str]) -> EvalConfig:
    """The run's EvalConfig from command-line flags; exits with a readable message if invalid."""
    parser = argparse.ArgumentParser(
        prog="poe eval-answers", description="Measure answer quality on a labelled dataset"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--answer-model")
    parser.add_argument("--answer-effort")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-effort")
    parser.add_argument(
        "--direct", action="store_true", help="judge request by request, not in a batch (2x price)"
    )
    parser.add_argument("--no-reuse", action="store_true", help="judge everything afresh")
    parser.add_argument("--reps", type=int)
    parser.add_argument("--max-cost", help="cost cap in USD, e.g. 0.50")
    parser.add_argument("--only", help="comma-separated case ids, e.g. payments-en,salary-pl")
    # Read by main(); declared here so --help lists it and the parser accepts it
    parser.add_argument("--yes", action="store_true", help="don't ask before spending")
    args = parser.parse_args(argv)

    raw: dict[str, Any] = {
        "dataset": args.dataset,
        "answer_model": args.answer_model,
        "answer_effort": args.answer_effort,
        "judge_model": args.judge_model,
        "judge_effort": args.judge_effort,
        "reps": args.reps,
        "max_cost_usd": args.max_cost,
        "only": tuple(i.strip() for i in args.only.split(",") if i.strip()) if args.only else None,
    }
    # A flag not given keeps EvalConfig's default
    values = {key: value for key, value in raw.items() if value is not None}
    if args.direct:
        values["use_batch"] = False
    if args.no_reuse:
        values["reuse_verdicts"] = False
    try:
        return EvalConfig.model_validate(values)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise SystemExit(f"Invalid eval settings: {problems}") from None


def check_dataset_matches_content(dataset: Path, content_dir: Path) -> None:
    """The public dataset only on the sample content, a private one only on the real content:
    the other way round every answer is wrong, and the run is paid for nothing."""
    public_dataset = dataset.name.endswith(PUBLIC_DATASET_SUFFIX)
    public_content = content_dir.name == PUBLIC_CONTENT_DIR
    if public_dataset != public_content:
        raise EvalConfigError(
            f"{dataset.name} asks about {'the sample' if public_dataset else 'the real'} content,"
            f" but CONTENT_DIR is {content_dir}: index the matching content and set CONTENT_DIR"
        )


# --- the run --------------------------------------------------------------------------------------


async def execute(
    config: EvalConfig,
    cases: Sequence[EvalCase],
    *,
    answer: Answerer,
    judge: Judge,
    runs_dir: Path,
    confirm: Confirm,
    write: Write,
    now: Callable[[], datetime],
) -> int:
    """Show what the run may cost, ask, run it and write its folder; returns the exit code."""
    try:
        selected = select_cases(cases, config.only)
        ceiling = check_affordable(config, len(selected))
    except (EvalConfigError, CostCapError) as error:
        write(f"Not run: {error}\n")
        return 1

    write(
        f"Dataset: {config.dataset} · {len(selected)} cases x {config.reps} rep(s)\n"
        f"Answers: {config.answer_model} (effort: {config.answer_effort or 'default'})"
        f" · Judge: {config.judge_model} ({config.judge_effort},"
        f" {'batch' if config.use_batch else 'direct'})\n"
    )
    if not confirm(f"Worst case: ${ceiling:.2f} (cap ${config.max_cost_usd}). Continue?"):
        write("Not run.\n")
        return 1

    started_at = now()
    total = len(selected) * config.reps
    result = await run_answer_eval(
        config,
        cases,
        answer=ProgressAnswerer(answer, total=total, write=write),
        judge=ProgressJudge(judge, write=write),
    )
    directory = runs_dir / run_dir_name(config, started_at)
    # Files in a worker thread: no blocking I/O on the event loop
    await asyncio.to_thread(write_run, directory, result, generated_at=started_at)

    summary = summarize(result)
    if summary.pass_rate is None:
        write("\nNothing was scored.")
    else:
        write(f"\nPassed {summary.passed}/{summary.scored}: {round(summary.pass_rate * 100)}%")
    write(f" · spent ${summary.total_cost_usd:.4f}\n")
    if summary.errors:
        write(f"{summary.errors} harness error(s): see the report\n")
    write(f"Report: {directory / 'report.md'}\n")
    return 0


class ProgressAnswerer:
    """Prints a line per answer, around any Answerer (a decorator, like the judge's)."""

    def __init__(self, inner: Answerer, *, total: int, write: Write) -> None:
        self._inner = inner
        self._total = total
        self._write = write
        self._count = 0

    async def __call__(self, question: str) -> AsyncIterator[AnswerEvent]:
        self._count += 1
        self._write(f"Answering {self._count}/{self._total} ... ")
        started = time.perf_counter()
        status = "failed"
        try:
            async for event in self._inner(question):
                if isinstance(event, AnswerDone):
                    status = f"ok (${event.cost_usd:.4f})"
                yield event
        finally:
            self._write(f"{status} ({time.perf_counter() - started:.1f} s)\n")


class ProgressJudge:
    def __init__(self, inner: Judge, *, write: Write) -> None:
        self._inner = inner
        self._write = write

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        self._write(f"Judging {len(requests)} answer(s) (a batch can take minutes) ... ")
        outcomes = await self._inner.judge_all(requests)
        self._write("done\n")
        return outcomes


# --- the run's folder -----------------------------------------------------------------------------


def run_dir_name(config: EvalConfig, started_at: datetime) -> str:
    """E.g. 2026-12-06_153012_answers_haiku-5-5-default: sorts by time, says what was run."""
    model = config.answer_model.removeprefix("claude-")
    return (
        f"{started_at:%Y-%m-%d_%H%M%S}_{config.dataset.name.split('.')[0]}"
        f"_{model}-{config.answer_effort or 'default'}"
    )


def write_run(directory: Path, result: RunResult, *, generated_at: datetime) -> None:
    """config.json (what was run), results.jsonl (one line per case and rep) and report.md."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.json").write_text(
        result.config.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    lines = [json.dumps(case_run_record(run), ensure_ascii=False) for run in result.runs]
    (directory / "results.jsonl").write_text("".join(f"{line}\n" for line in lines), "utf-8")
    (directory / "report.md").write_text(
        render_report(result, generated_at=generated_at), encoding="utf-8"
    )


def case_run_record(run: CaseRun) -> dict[str, Any]:
    """One run as plain JSON: the full trace, from the retrieved passages to the score."""
    answer = run.answer
    return {
        "key": run.key,
        "case_id": run.case.id,
        "rep": run.rep,
        "category": run.case.category.value,
        "question": run.case.question,
        "error": run.error,
        "passed": run.score.passed if run.score is not None else None,
        "answer": None
        if answer is None
        else {
            "text": answer.text,
            "model": answer.model,
            "stop_reason": answer.stop_reason,
            "cited_texts": list(answer.cited_texts),
            "passages": [
                {
                    "title": " > ".join((p.document_path, *p.heading_path)),
                    "score": p.score,
                    "pinned": p.pinned,
                    "text": p.content,
                }
                for p in answer.passages
            ],
            "usage": dataclasses.asdict(answer.usage),
            "duration_ms": answer.duration_ms,
        },
        "checks": dataclasses.asdict(run.checks) if run.checks is not None else None,
        "verdict": run.verdict.model_dump(mode="json") if run.verdict is not None else None,
        "score": dataclasses.asdict(run.score) if run.score is not None else None,
        "answer_cost_usd": str(run.answer_cost_usd),
        "judge_cost_usd": str(run.judge_cost_usd),
        "cached": run.cached,
    }


# --- wiring ---------------------------------------------------------------------------------------


def build_judge(
    config: EvalConfig, client: AsyncAnthropic, sessionmaker: async_sessionmaker[AsyncSession]
) -> Judge:
    """Cache → log → model: a cached verdict is neither paid for nor logged."""
    inner: Judge = (
        AnthropicBatchJudge(client, model=config.judge_model, effort=config.judge_effort)
        if config.use_batch
        else AnthropicJudge(client, model=config.judge_model, effort=config.judge_effort)
    )
    recording = RecordingJudge(inner, model=config.judge_model, sessionmaker=sessionmaker)
    return CachingJudge(
        recording,
        store=JsonlVerdictStore(VERDICT_CACHE),
        model=config.judge_model,
        effort=config.judge_effort,
        reuse=config.reuse_verdicts,
    )


def build_answerer(config: EvalConfig, deps: AssistantDependencies) -> Answerer:
    """ask() as the runner's Answerer: logged as an eval call, with the eval's model and effort.

    The stored settings are read as for the chat, with only the model swapped, so the kill
    switch stops evals too.
    """

    async def load_settings(session: AsyncSession) -> RuntimeSettings:
        stored = await load_runtime_settings(session)
        return dataclasses.replace(stored, model=config.answer_model)

    eval_deps = dataclasses.replace(deps, load_settings=load_settings)

    def answer(question: str) -> AsyncIterator[AnswerEvent]:
        return ask(
            question, eval_deps, origin=RequestOrigin.EVAL_ANSWER, effort=config.answer_effort
        )

    return answer


def _confirm(prompt: str) -> bool:
    try:
        reply = input(f"{prompt} [y/N] ")
    except EOFError:  # no one to answer (not a terminal): the answer is no
        print()
        return False
    return reply.strip().casefold() in {"y", "yes"}


def _print(text: str) -> None:
    print(text, end="", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    config = parse_config(args)
    confirm: Confirm = (lambda _prompt: True) if "--yes" in args else _confirm
    settings = get_settings()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("app.modules.evals").setLevel(logging.INFO)  # batch id, skipped lines

    try:
        check_dataset_matches_content(config.dataset, settings.content_dir)
        cases = load_dataset(config.dataset)
    except (EvalConfigError, DatasetError) as error:
        raise SystemExit(str(error)) from None
    owner_name = settings.owner_name
    if not owner_name:
        raise SystemExit("OWNER_NAME is not set: add it to the .env file")
    try:
        llm = create_llm_provider(settings)
    except LLMConfigurationError as error:
        raise SystemExit(str(error)) from error
    # Built before the event loop starts: no blocking file I/O inside async code
    owner_rules = load_owner_rules(settings.content_dir)
    embedder = create_embedder(settings)

    async def run() -> int:
        engine = create_engine(settings.database_url)
        try:
            sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
            deps = AssistantDependencies(
                sessionmaker=sessionmaker,
                embedder=embedder,
                llm=llm,
                owner_name=owner_name,
                owner_rules=owner_rules,
            )
            async with _judge_client(settings) as client:
                return await execute(
                    config,
                    cases,
                    answer=build_answerer(config, deps),
                    judge=build_judge(config, client, sessionmaker),
                    runs_dir=RUNS_DIR,
                    confirm=confirm,
                    write=_print,
                    now=lambda: datetime.now(UTC),
                )
        finally:
            await engine.dispose()

    sys.exit(asyncio.run(run()))


def _judge_client(settings: Settings) -> AsyncAnthropic:
    key = settings.anthropic_api_key
    if key is None:  # create_llm_provider has already refused a missing key
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    return AsyncAnthropic(
        api_key=key.get_secret_value(),
        timeout=JUDGE_TIMEOUT_SECONDS,
        max_retries=JUDGE_MAX_RETRIES,
    )


if __name__ == "__main__":
    main()
