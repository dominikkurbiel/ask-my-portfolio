"""Evals: measure answer quality on a labelled set of questions."""

from app.modules.evals.checks import (
    MAX_ANSWER_WORDS,
    MAX_BULLETS,
    MAX_COPIED_WORDS,
    AnswerSnapshot,
    CodeChecks,
    run_code_checks,
)
from app.modules.evals.dataset import (
    ANSWERABLE,
    Category,
    DatasetError,
    EvalCase,
    Language,
    load_dataset,
)
from app.modules.evals.judge import (
    JUDGE_OUTPUT_SCHEMA,
    FactVerdict,
    JudgedPassage,
    JudgeInput,
    JudgePrompt,
    JudgeVerdict,
    build_judge_prompt,
)
from app.modules.evals.scoring import CaseScore, InvalidVerdictError, score_case

__all__ = [
    "ANSWERABLE",
    "JUDGE_OUTPUT_SCHEMA",
    "MAX_ANSWER_WORDS",
    "MAX_BULLETS",
    "MAX_COPIED_WORDS",
    "AnswerSnapshot",
    "CaseScore",
    "Category",
    "CodeChecks",
    "DatasetError",
    "EvalCase",
    "FactVerdict",
    "InvalidVerdictError",
    "JudgeInput",
    "JudgePrompt",
    "JudgeVerdict",
    "JudgedPassage",
    "Language",
    "build_judge_prompt",
    "load_dataset",
    "run_code_checks",
    "score_case",
]
