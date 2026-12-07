"""Reuse verdicts already paid for, instead of asking the judge model again.

A decorator around any Judge, meant to wrap RecordingJudge: a hit never reaches it, so it is
neither paid for nor logged as a call. The cache key is a hash of everything that shapes the
verdict, so nothing ever has to be invalidated by hand: change the answer, the judge's prompt,
model, effort or the verdict's schema, and the key changes with it.
"""

import hashlib
import json
from collections.abc import Sequence

from app.modules.evals.judge import JUDGE_OUTPUT_SCHEMA, JudgePrompt, JudgeVerdict
from app.modules.evals.port import (
    Judge,
    Judged,
    JudgeFailed,
    JudgeOutcome,
    JudgeRequest,
    VerdictStore,
)
from app.modules.llm import Effort, Usage

_NO_USAGE = Usage(input_tokens=0, output_tokens=0)


def verdict_cache_key(prompt: JudgePrompt, *, model: str, effort: Effort) -> str:
    """SHA-256 of everything that shapes a verdict.

    The parts are hashed as one JSON list, not glued together: "ab" + "c" and "a" + "bc"
    must not give the same key.
    """
    parts = [model, effort, prompt.system, prompt.user, JUDGE_OUTPUT_SCHEMA]
    encoded = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


class CachingJudge:
    def __init__(
        self,
        inner: Judge,
        *,
        store: VerdictStore,
        model: str,
        effort: Effort,
        reuse: bool = True,
    ) -> None:
        """`reuse=False` judges everything afresh (e.g. to see how stable the judge is), but
        still stores the new verdicts."""
        self._inner = inner
        self._store = store
        self._model = model
        self._effort: Effort = effort
        self._reuse = reuse

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        cache_keys = [
            verdict_cache_key(r.prompt, model=self._model, effort=self._effort) for r in requests
        ]
        outcomes: list[JudgeOutcome | None] = [None] * len(requests)
        first_by_cache_key: dict[str, int] = {}  # the request sent for each prompt
        duplicates: list[tuple[int, int]] = []  # (request, the identical one that was sent)

        for index, (request, cache_key) in enumerate(zip(requests, cache_keys, strict=True)):
            stored = await self._store.get(cache_key) if self._reuse else None
            if stored is not None:
                outcomes[index] = self._hit(request.key, stored)
            elif cache_key in first_by_cache_key:
                duplicates.append((index, first_by_cache_key[cache_key]))
            else:
                first_by_cache_key[cache_key] = index

        to_send = list(first_by_cache_key.values())
        if to_send:
            # One call, so all misses go out in one batch
            fresh = await self._inner.judge_all([requests[index] for index in to_send])
            for index, outcome in zip(to_send, fresh, strict=True):
                outcomes[index] = outcome
                # Only verdicts are kept: a failure is tried again next time
                if isinstance(outcome, Judged):
                    await self._store.put(cache_keys[index], outcome.verdict)

        for index, first in duplicates:
            outcomes[index] = self._copy(requests[index].key, outcomes[first])

        return [outcome for outcome in outcomes if outcome is not None]

    def _hit(self, key: str, verdict: JudgeVerdict) -> Judged:
        return Judged(
            key=key, verdict=verdict, model=self._model, usage=_NO_USAGE, batch=False, cached=True
        )

    def _copy(self, key: str, original: JudgeOutcome | None) -> JudgeOutcome:
        """The outcome of an identical prompt, under this request's key; paid for only once."""
        if isinstance(original, Judged):
            return self._hit(key, original.verdict)
        if isinstance(original, JudgeFailed):
            return JudgeFailed(key=key, reason=original.reason, detail=original.detail)
        return JudgeFailed(key=key, reason="missing")
