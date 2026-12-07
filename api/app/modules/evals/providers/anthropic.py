"""Judge adapters for Anthropic: one request at a time, or all of them in a Message Batch.

Both send the same request (the judge prompt plus the verdict's JSON schema as structured
output) and read the reply the same way; only the transport differs.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import cast

from anthropic import APIError, AsyncAnthropic
from anthropic.types import Message
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages import (
    MessageBatchErroredResult,
    MessageBatchResult,
    MessageBatchSucceededResult,
)
from anthropic.types.messages.batch_create_params import Request
from pydantic import ValidationError

from app.modules.evals.judge import JUDGE_MAX_TOKENS, JUDGE_OUTPUT_SCHEMA, JudgeVerdict
from app.modules.evals.port import Judged, JudgeFailed, JudgeOutcome, JudgeRequest
from app.modules.llm import Effort, usage_from_anthropic

logger = logging.getLogger(__name__)

DEFAULT_JUDGE_EFFORT: Effort = "low"


def build_judge_params(
    request: JudgeRequest, *, model: str, effort: Effort = DEFAULT_JUDGE_EFFORT
) -> MessageCreateParamsNonStreaming:
    """The Messages API arguments for one judge request.

    The rules go in `system`, the graded material in the user message; the reply must follow
    the verdict's JSON schema (structured output), so it always parses.
    """
    return cast(
        MessageCreateParamsNonStreaming,
        {
            "model": model,
            "max_tokens": JUDGE_MAX_TOKENS,
            "system": request.prompt.system,
            "messages": [{"role": "user", "content": request.prompt.user}],
            "output_config": {
                "effort": effort,
                "format": {"type": "json_schema", "schema": JUDGE_OUTPUT_SCHEMA},
            },
        },
    )


def read_judge_message(key: str, message: Message, *, model: str, batch: bool) -> JudgeOutcome:
    """The verdict in a finished reply, or why there is none."""
    usage = usage_from_anthropic(message.usage)

    def failed(reason: str, detail: str = "") -> JudgeFailed:
        return JudgeFailed(
            key=key, reason=reason, detail=detail, model=message.model, usage=usage, batch=batch
        )

    # A silently substituted model would make the comparison meaningless
    if not message.model.startswith(model):
        return failed("model_mismatch", f"asked for {model}, got {message.model}")
    if message.stop_reason in ("refusal", "max_tokens"):
        return failed(message.stop_reason)
    text = "".join(block.text for block in message.content if block.type == "text")
    try:
        verdict = JudgeVerdict.model_validate_json(text)
    except ValidationError as error:
        return failed("invalid_output", str(error.errors()[:1]))
    return Judged(key=key, verdict=verdict, model=message.model, usage=usage, batch=batch)


class AnthropicJudge:
    """One Messages API call per request, a few at a time. For pilots and quick checks."""

    def __init__(
        self,
        client: AsyncAnthropic,
        *,
        model: str,
        effort: Effort = DEFAULT_JUDGE_EFFORT,
        concurrency: int = 4,
    ) -> None:
        self._client = client
        self._model = model
        self._effort: Effort = effort
        self._slots = asyncio.Semaphore(concurrency)

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        return list(await asyncio.gather(*(self._judge(request) for request in requests)))

    async def _judge(self, request: JudgeRequest) -> JudgeOutcome:
        params = build_judge_params(request, model=self._model, effort=self._effort)
        async with self._slots:
            try:
                # The SDK already retries rate limits and 5xx errors with backoff
                message = await self._client.messages.create(**params)
            except APIError as error:
                return JudgeFailed(key=request.key, reason="api_error", detail=type(error).__name__)
        return read_judge_message(request.key, message, model=self._model, batch=False)


type Sleep = Callable[[float], Awaitable[None]]


class AnthropicBatchJudge:
    """All requests in one Message Batch: half the price, results usually within minutes.

    Polls until the batch ends (the API guarantees at most 24 hours), then reads the results;
    a request without a result is reported as failed, never dropped. A running batch is billed
    whatever happens here, so: creating it is sent once, never retried (a retry after a timeout
    could start a second batch); a few failed polls are waited out; when polling keeps failing
    or the run is interrupted, the batch is cancelled. An ended batch is never cancelled: if its
    results can't be read, its id is logged so they can be downloaded later. One case is left
    open: a create that times out after reaching the server starts a batch nobody reads.
    """

    def __init__(
        self,
        client: AsyncAnthropic,
        *,
        model: str,
        effort: Effort = DEFAULT_JUDGE_EFFORT,
        poll_seconds: float = 30.0,
        max_failed_polls: int = 5,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._client = client
        self._model = model
        self._effort: Effort = effort
        self._poll_seconds = poll_seconds
        self._max_failed_polls = max_failed_polls
        self._sleep = sleep

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        if not requests:
            return []
        try:
            batch = await self._client.with_options(max_retries=0).messages.batches.create(
                requests=[
                    Request(
                        custom_id=request.key,
                        params=build_judge_params(request, model=self._model, effort=self._effort),
                    )
                    for request in requests
                ]
            )
        except APIError as error:
            detail = type(error).__name__
            return [JudgeFailed(key=r.key, reason="api_error", detail=detail) for r in requests]
        logger.info("Judge batch %s created with %d requests", batch.id, len(requests))

        try:
            await self._wait_until_ended(batch.id)
        except APIError as error:
            logger.warning("Judge batch %s failed (%s); cancelling it", batch.id, error)
            await self._cancel(batch.id)
            return _all_failed(requests, error)
        except asyncio.CancelledError:
            logger.warning("Run interrupted; cancelling judge batch %s", batch.id)
            await self._cancel(batch.id)
            raise

        try:
            by_key = await self._read_results(batch.id)
        except APIError as error:
            logger.warning(
                "Could not read the results of ended judge batch %s (%s); they stay downloadable",
                batch.id,
                error,
            )
            return _all_failed(requests, error)
        return [
            by_key.get(r.key) or JudgeFailed(key=r.key, reason="missing", batch=True)
            for r in requests
        ]

    async def _wait_until_ended(self, batch_id: str) -> None:
        failed_polls = 0
        while True:
            await self._sleep(self._poll_seconds)
            try:
                batch = await self._client.messages.batches.retrieve(batch_id)
            except APIError:
                failed_polls += 1
                if failed_polls > self._max_failed_polls:
                    raise
                continue
            failed_polls = 0
            if batch.processing_status == "ended":
                return

    async def _read_results(self, batch_id: str) -> dict[str, JudgeOutcome]:
        failures = 0
        while True:
            try:
                by_key: dict[str, JudgeOutcome] = {}
                async for item in await self._client.messages.batches.results(batch_id):
                    by_key[item.custom_id] = self._outcome(item.custom_id, item.result)
                return by_key
            except APIError:
                failures += 1
                if failures > self._max_failed_polls:
                    raise
                await self._sleep(self._poll_seconds)

    async def _cancel(self, batch_id: str) -> None:
        """Best effort: requests already processed are billed anyway, the rest are not."""
        try:
            # Shielded: an interrupted run still gets to send the cancel
            await asyncio.shield(self._client.messages.batches.cancel(batch_id))
        except (APIError, asyncio.CancelledError) as error:
            logger.warning("Could not cancel judge batch %s (%s)", batch_id, error)

    def _outcome(self, key: str, result: MessageBatchResult) -> JudgeOutcome:
        if isinstance(result, MessageBatchSucceededResult):
            return read_judge_message(key, result.message, model=self._model, batch=True)
        if isinstance(result, MessageBatchErroredResult):
            detail = result.error.error.type
            return JudgeFailed(key=key, reason="api_error", detail=detail, batch=True)
        # Canceled, or expired (not processed within 24 hours)
        return JudgeFailed(key=key, reason=result.type, batch=True)


def _all_failed(requests: Sequence[JudgeRequest], error: APIError) -> list[JudgeOutcome]:
    detail = type(error).__name__
    return [JudgeFailed(key=r.key, reason="api_error", detail=detail, batch=True) for r in requests]
