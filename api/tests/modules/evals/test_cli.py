"""The eval CLI: flags, the dataset/content guard, asking before spending and the run's folder.

The answerer and judge are fakes: no database, no network, no cost.
"""

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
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
from app.modules.evals import CaseLanguage, Category, EvalCase, FactVerdict, JudgeVerdict
from app.modules.evals.cli import (
    check_dataset_matches_content,
    execute,
    parse_config,
    run_dir_name,
)
from app.modules.evals.config import EvalConfig, EvalConfigError
from app.modules.evals.port import JudgeRequest
from app.modules.evals.providers.fake import FakeJudge
from app.modules.llm import Usage
from app.modules.retrieval import SearchResult

STARTED_AT = datetime(2026, 12, 6, 15, 30, 12, tzinfo=UTC)
CASE = EvalCase(
    id="payments-en",
    question="Did Jane build anything with payments?",
    category=Category.FACT,
    language=CaseLanguage.EN,
    facts=("built a billing service",),
)
PASSAGE = SearchResult(
    chunk_id=1,
    source="cv",
    document_path="cv.md",
    heading_path=("Experience",),
    content="Jane built a billing service at Acme Payments.",
    score=0.8,
)
SOURCE = Source(chunk_id=1, document_path="cv.md", heading_path=("Experience",))


class FakeAnswerer:
    def __init__(self) -> None:
        self.questions: list[str] = []

    async def __call__(self, question: str) -> AsyncIterator[AnswerEvent]:
        self.questions.append(question)
        yield AnswerStarted(retrieved=(PASSAGE,), max_cost_usd=Decimal("0.002"))
        yield AnswerText(text="Jane built a billing service.")
        yield AnswerCitation(source=SOURCE, cited_text=PASSAGE.content)
        yield AnswerDone(
            model="claude-haiku-5-5",
            usage=Usage(input_tokens=900, output_tokens=40),
            cost_usd=Decimal("0.0004"),
            stop_reason="end_turn",
            sources=(SOURCE,),
        )


def verdict(_: JudgeRequest) -> JudgeVerdict:
    return JudgeVerdict(
        reasoning="Names the billing service.",
        facts=(FactVerdict(fact="built a billing service", present=True),),
        unsupported_claims=(),
        must_not_violations=(),
        refused=False,
        language_matches=True,
    )


async def run_cli(
    tmp_path: Path, config: EvalConfig, *, answer_yes: bool = True
) -> tuple[int, FakeAnswerer, str]:
    answerer = FakeAnswerer()
    output: list[str] = []
    code = await execute(
        config,
        (CASE,),
        answer=answerer,
        judge=FakeJudge(verdict),
        runs_dir=tmp_path,
        confirm=lambda _prompt: answer_yes,
        write=output.append,
        now=lambda: STARTED_AT,
    )
    return code, answerer, "".join(output)


# Plain (sync) helpers: async test code mustn't block the event loop on file I/O


def run_folders(runs_dir: Path) -> list[Path]:
    return list(runs_dir.iterdir())


def read_run(directory: Path) -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in directory.iterdir()}


# --- flags ----------------------------------------------------------------------------------------


def test_no_flags_give_the_default_config_on_the_private_dataset() -> None:
    config = parse_config([])

    assert config.dataset.parts[-2:] == ("private", "answers.yaml")
    assert (config.use_batch, config.reuse_verdicts, config.reps) == (True, True, 1)


def test_flags_fill_the_config() -> None:
    config = parse_config(
        [
            "--dataset",
            "evals/answers.example.yaml",
            "--answer-effort",
            "medium",
            "--direct",
            "--no-reuse",
            "--reps",
            "3",
            "--max-cost",
            "0.50",
            "--only",
            "payments-en, salary-pl",
        ]
    )

    assert config.dataset == Path("evals/answers.example.yaml")
    assert config.answer_effort == "medium"
    assert (config.use_batch, config.reuse_verdicts, config.reps) == (False, False, 3)
    assert config.max_cost_usd == Decimal("0.50")
    assert config.only == ("payments-en", "salary-pl")


@pytest.mark.parametrize(
    "flags", [["--reps", "9"], ["--answer-model", "gpt-4o"], ["--max-cost", "100"]]
)
def test_an_invalid_flag_exits_with_a_message(flags: list[str]) -> None:
    with pytest.raises(SystemExit, match="Invalid eval settings"):
        parse_config(flags)


# --- the dataset must match the content -----------------------------------------------------------


@pytest.mark.parametrize(
    ("dataset", "content"),
    [("answers.example.yaml", "content.example"), ("answers.yaml", "content")],
)
def test_a_dataset_matching_its_content_passes(dataset: str, content: str) -> None:
    check_dataset_matches_content(Path("evals") / dataset, Path("/repo") / content)


@pytest.mark.parametrize(
    ("dataset", "content"),
    [("answers.example.yaml", "content"), ("answers.yaml", "content.example")],
)
def test_a_dataset_on_the_wrong_content_is_refused(dataset: str, content: str) -> None:
    with pytest.raises(EvalConfigError, match="CONTENT_DIR"):
        check_dataset_matches_content(Path("evals") / dataset, Path("/repo") / content)


# --- running --------------------------------------------------------------------------------------


def test_run_folder_name_says_when_and_what_was_run() -> None:
    config = EvalConfig(dataset=Path("evals/answers.example.yaml"), answer_effort="medium")

    assert run_dir_name(config, STARTED_AT) == "2026-12-06_153012_answers_haiku-5-5-medium"


async def test_declining_runs_nothing_and_writes_nothing(tmp_path: Path) -> None:
    code, answerer, output = await run_cli(
        tmp_path, EvalConfig(dataset=Path("answers.yaml")), answer_yes=False
    )

    assert code == 1
    assert answerer.questions == []
    assert run_folders(tmp_path) == []
    assert "Not run." in output


async def test_a_run_over_its_cap_is_not_offered(tmp_path: Path) -> None:
    config = EvalConfig(
        dataset=Path("answers.yaml"),
        answer_model="claude-opus-5-5",
        reps=5,
        max_cost_usd=Decimal("0.05"),
    )

    code, answerer, output = await run_cli(tmp_path, config)

    assert code == 1
    assert answerer.questions == []
    assert "Not run" in output


async def test_a_run_writes_its_config_results_and_report(tmp_path: Path) -> None:
    config = EvalConfig(dataset=Path("answers.yaml"))

    code, answerer, output = await run_cli(tmp_path, config)

    assert code == 0
    assert answerer.questions == [CASE.question]
    (directory,) = run_folders(tmp_path)
    assert directory.name == run_dir_name(config, STARTED_AT)
    files = read_run(directory)
    assert EvalConfig.model_validate_json(files["config.json"]) == config
    (line,) = files["results.jsonl"].splitlines()
    record = json.loads(line)
    assert (record["key"], record["passed"], record["error"]) == ("payments-en_r0", True, None)
    assert record["answer"]["passages"][0]["title"] == "cv.md > Experience"
    assert record["answer_cost_usd"] == "0.0004"
    assert "Passed 1/1" in files["report.md"]
    assert "Passed 1/1: 100%" in output
    assert str(directory / "report.md") in output
