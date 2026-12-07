"""The port: how the eval asks a judge model for verdicts, whatever calls it and however.

The runner depends only on these types. Adapters: Anthropic one request at a time, Anthropic
through the Message Batches API (half the price, results within minutes to hours), and a fake.
Verdicts already paid for are kept in a VerdictStore: in memory, or a JSONL file.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.modules.evals.judge import JudgePrompt, JudgeVerdict
from app.modules.llm import Usage


@dataclass(frozen=True)
class JudgeRequest:
    # Identifies the request in the results: letters, digits, "_" and "-" only, at most 64
    # characters (the Batches API's custom_id rules)
    key: str
    prompt: JudgePrompt


@dataclass(frozen=True)
class Judged:
    key: str
    verdict: JudgeVerdict
    model: str  # as the API reported it, not as requested
    usage: Usage
    batch: bool  # priced at the batch discount
    cached: bool = False  # reused from an earlier call: no model was asked, nothing was paid


@dataclass(frozen=True)
class JudgeFailed:
    """No usable verdict: a harness problem, never a failed answer.

    `reason` is a failure class (api_error, refusal, max_tokens, invalid_output,
    model_mismatch, expired, canceled, missing); model and usage are set when the call
    completed, because a billed failure still counts as spend.
    """

    key: str
    reason: str
    detail: str = ""
    model: str | None = None
    usage: Usage | None = None
    batch: bool = False


type JudgeOutcome = Judged | JudgeFailed


class Judge(Protocol):
    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        """One outcome per request, in the same order."""
        ...


class VerdictStore(Protocol):
    """Verdicts already paid for, by cache key (see caching.verdict_cache_key)."""

    async def get(self, key: str) -> JudgeVerdict | None: ...

    async def put(self, key: str, verdict: JudgeVerdict) -> None: ...
