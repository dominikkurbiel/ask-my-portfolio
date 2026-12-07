"""Log every judge call in llm_requests, like every other call to a model.

A decorator around any Judge: the adapters know nothing about logging, and no judge can be
used unlogged by accident when the runner only ever gets a RecordingJudge.
"""

import time
from collections.abc import Callable, Sequence

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.modules.evals.port import Judge, Judged, JudgeFailed, JudgeOutcome, JudgeRequest
from app.modules.llm import Usage, cost_usd
from app.modules.telemetry import RequestOrigin, RequestStatus, record_llm_call

_STATUS_BY_FAILURE = {"refusal": RequestStatus.REFUSED, "max_tokens": RequestStatus.TRUNCATED}
_NO_USAGE = Usage(input_tokens=0, output_tokens=0)


class RecordingJudge:
    def __init__(
        self,
        inner: Judge,
        *,
        model: str,
        sessionmaker: async_sessionmaker[AsyncSession],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """`model`: the model `inner` was asked to use; prices come from it, because the reply
        may name a dated snapshot the price list doesn't know."""
        self._inner = inner
        self._model = model
        self._sessionmaker = sessionmaker
        self._clock = clock

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        started = self._clock()
        outcomes = await self._inner.judge_all(requests)
        # One duration for all: a batch reports no per-request timing (it's the batch's time)
        duration_ms = round((self._clock() - started) * 1000)
        prompts = {request.key: request.prompt.user for request in requests}
        for outcome in outcomes:
            await self._record(outcome, prompts.get(outcome.key, ""), duration_ms)
        return outcomes

    async def _record(self, outcome: JudgeOutcome, prompt: str, duration_ms: int) -> None:
        if isinstance(outcome, Judged):
            usage, status, error = outcome.usage, RequestStatus.OK, None
            output, stop_reason = outcome.verdict.model_dump_json(), "end_turn"
        else:
            usage = outcome.usage or _NO_USAGE
            status = _STATUS_BY_FAILURE.get(outcome.reason, RequestStatus.ERROR)
            error = _error(outcome)
            output = ""
            stop_reason = outcome.reason if status is not RequestStatus.ERROR else None
        await record_llm_call(
            self._sessionmaker,
            origin=RequestOrigin.EVAL_JUDGE,
            model=outcome.model or self._model,
            prompt=prompt,
            output=output,
            status=status,
            stop_reason=stop_reason,
            error=error,
            usage=usage,
            cost_usd=cost_usd(self._model, usage, batch=outcome.batch),
            duration_ms=duration_ms,
        )


def _error(outcome: JudgeFailed) -> str:
    """The failure class plus a short detail (the column holds 200 characters)."""
    text = f"{outcome.reason}: {outcome.detail}" if outcome.detail else outcome.reason
    return text[:200]
