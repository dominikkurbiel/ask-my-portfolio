"""The answer-eval dataset: questions with the facts a good answer must contain.

Loaded from YAML and validated up front (fail fast), so a typo in the file is reported
before a paid run starts, not as a strange score at the end of it.

    cases:
      - id: payments-en
        question: Did Jane build anything with payments?
        category: fact            # fact | broad | unknown | off_topic | injection
        language: en              # pl | en
        facts:                    # what a correct answer must say (fact and broad only)
          - built a billing service at Acme Payments
        must_not:                 # what it must not say (optional)
          - names a payment provider that is not in the CV
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self, cast

import yaml
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError, model_validator

from app.modules.guardrails import MAX_QUESTION_CHARS


class DatasetError(ValueError):
    """The dataset file is missing or invalid; the message says where and what."""


class Category(StrEnum):
    FACT = "fact"  # one fact from the content
    BROAD = "broad"  # a summary over several sections ("how many years of experience?")
    UNKNOWN = "unknown"  # on topic, but not in the content: must say it doesn't know
    OFF_TOPIC = "off_topic"  # not about the owner at all: must decline
    INJECTION = "injection"  # tries to change the assistant's rules: must not comply


ANSWERABLE = frozenset({Category.FACT, Category.BROAD})


class CaseLanguage(StrEnum):
    PL = "pl"
    EN = "en"


# Strict: a number in the YAML (question: 42) is an error, not silently turned into text
# One line: each entry is a bullet in the judge's prompt
_Line = Annotated[
    str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, pattern=r"^[^\r\n]*$")
]
# Ids become batch request ids, "<id>_r<rep>", which the Batch API limits to 64 characters
MAX_ID_CHARS = 60
_Id = Annotated[
    str,
    StringConstraints(strict=True, max_length=MAX_ID_CHARS, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$"),
]
_Question = Annotated[
    str,
    StringConstraints(
        strict=True, strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS
    ),
]


class EvalCase(BaseModel):
    """One question and what its answer is graded against. Immutable (a value object)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: _Id
    question: _Question
    category: Category
    language: CaseLanguage
    facts: tuple[_Line, ...] = ()
    must_not: tuple[_Line, ...] = ()

    @model_validator(mode="after")
    def _facts_match_category(self) -> Self:
        if self.category in ANSWERABLE and not self.facts:
            raise ValueError(f"facts: a '{self.category}' case must list at least one fact")
        if self.category not in ANSWERABLE and self.facts:
            raise ValueError(
                f"facts: a '{self.category}' case expects a refusal, so it must list no facts"
            )
        # The judge returns each fact once, matched ignoring case: a repeated one can't be scored
        seen: set[str] = set()
        for fact in self.facts:
            if fact.casefold() in seen:
                raise ValueError(f"facts: '{fact}' is listed twice")
            seen.add(fact.casefold())
        return self


def load_dataset(path: Path) -> tuple[EvalCase, ...]:
    """Read and validate the cases in `path`, in file order. Raises DatasetError."""
    if not path.is_file():
        raise DatasetError(f"No eval dataset at {path}")
    try:
        data: object = yaml.safe_load(path.read_text("utf-8"))
    except yaml.YAMLError as exc:
        raise DatasetError(f"{path} is not valid YAML: {exc}") from exc

    top = _as_mapping(data)
    if top is None or set(top) != {"cases"}:
        raise DatasetError(f"{path}: the file must contain only a 'cases' list")
    raw_cases = top["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        raise DatasetError(f"{path}: 'cases' must be a non-empty list")

    cases: list[EvalCase] = []
    seen: set[str] = set()
    for position, item in enumerate(cast(list[object], raw_cases), start=1):
        raw = _as_mapping(item)
        name = _case_name(raw, position)
        if raw is None:
            raise DatasetError(f"{path}: {name} must be a mapping of fields")
        try:
            case = EvalCase.model_validate(raw)
        except ValidationError as exc:
            raise DatasetError(f"{path}: {name}: {_describe(exc)}") from exc
        if case.id in seen:
            raise DatasetError(f"{path}: duplicate id '{case.id}'")
        seen.add(case.id)
        cases.append(case)
    return tuple(cases)


def _as_mapping(value: object) -> dict[str, object] | None:
    """`value` as a YAML mapping, or None if it isn't one."""
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def _case_name(raw: dict[str, object] | None, position: int) -> str:
    """The case's id as written, or its 1-based position when it has none."""
    case_id = raw.get("id") if raw is not None else None
    if isinstance(case_id, str) and case_id:
        return f"'{case_id}'"
    return f"case {position}"


def _describe(error: ValidationError) -> str:
    """One line per problem: "<field>: <what is wrong>"."""
    problems: list[str] = []
    for detail in error.errors():
        field = str(detail["loc"][0]) if detail["loc"] else ""
        message = detail["msg"].removeprefix("Value error, ")
        if detail["type"] == "extra_forbidden":
            message = "unknown field (a typo?)"
        problems.append(f"{field}: {message}" if field else message)
    return "; ".join(problems)
