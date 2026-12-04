"""The settings of one answer-eval run, and choosing which cases it runs.

Built from CLI flags now and from an admin form later: both hand raw input to
EvalConfig.model_validate, so a bad value is rejected before anything is paid.
"""

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from app.modules.evals.dataset import EvalCase
from app.modules.llm import DEFAULT_MODEL, MODELS, Effort

# Stronger than the answering model, at a fraction of Opus's price (50% less again in a batch)
DEFAULT_JUDGE_MODEL = "claude-sonnet-5-5"
MAX_REPS = 5
# Big enough for several full runs; small enough that a typo like 100 is refused
MAX_COST_CAP_USD = Decimal(10)


class EvalConfigError(ValueError):
    """The config doesn't fit the dataset it is run on."""


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: Path
    answer_model: str = DEFAULT_MODEL
    answer_effort: Effort | None = None  # None: the model's own effort from the registry
    judge_model: str = DEFAULT_JUDGE_MODEL
    judge_effort: Effort = "low"
    use_batch: StrictBool = True  # strict: "no" from a form must not quietly become True
    reuse_verdicts: StrictBool = True
    reps: Annotated[int, Field(ge=1, le=MAX_REPS)] = 1
    # Not strict: "1.50" from a CLI flag becomes Decimal("1.50"), exactly
    max_cost_usd: Annotated[Decimal, Field(gt=0, le=MAX_COST_CAP_USD)] = Decimal(2)
    only: tuple[str, ...] = ()  # ids of the cases to run; empty: all

    @field_validator("answer_model", "judge_model")
    @classmethod
    def _registered(cls, model: str) -> str:
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; known: {', '.join(sorted(MODELS))}")
        return model


def select_cases(cases: Sequence[EvalCase], only: Sequence[str]) -> tuple[EvalCase, ...]:
    """The cases to run, in dataset order: all of them, or those listed in `only`."""
    if not only:
        return tuple(cases)
    wanted = set(only)
    unknown = sorted(wanted - {case.id for case in cases})
    if unknown:
        # A typo must not quietly turn into a run of fewer (or zero) cases
        raise EvalConfigError(f"no such cases in the dataset: {', '.join(unknown)}")
    return tuple(case for case in cases if case.id in wanted)
