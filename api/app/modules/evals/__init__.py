"""Evals: measure answer quality on a labelled set of questions."""

from app.modules.evals.checks import (
    MAX_ANSWER_WORDS,
    MAX_BULLETS,
    MAX_COPIED_WORDS,
    MAX_OVERVIEW_BULLETS,
    MAX_OVERVIEW_WORDS,
    AnswerSnapshot,
    CodeChecks,
    length_limits,
    run_code_checks,
)
from app.modules.evals.dataset import (
    ANSWERABLE,
    CaseLanguage,
    Category,
    DatasetError,
    EvalCase,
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
    "MAX_OVERVIEW_BULLETS",
    "MAX_OVERVIEW_WORDS",
    "AnswerSnapshot",
    "CaseLanguage",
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
    "build_judge_prompt",
    "length_limits",
    "load_dataset",
    "run_code_checks",
    "score_case",
]
