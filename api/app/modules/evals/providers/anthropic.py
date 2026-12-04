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

from app.modules.evals.judge import JUDGE_OUTPUT_SCHEMA, JudgeVerdict
from app.modules.evals.port import Judged, JudgeFailed, JudgeOutcome, JudgeRequest
from app.modules.llm import usage_from_anthropic

logger = logging.getLogger(__name__)

# Reasoning plus one line per fact and claim: a few hundred tokens. The cap only stops a
# runaway reply; a verdict cut off by it is recorded as a failure, never scored.
JUDGE_MAX_TOKENS = 4096
DEFAULT_JUDGE_EFFORT = "low"


def build_judge_params(
    request: JudgeRequest, *, model: str, effort: str = DEFAULT_JUDGE_EFFORT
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
        effort: str = DEFAULT_JUDGE_EFFORT,
        concurrency: int = 4,
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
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
    a request without a result is reported as failed, never dropped.
    """

    def __init__(
        self,
        client: AsyncAnthropic,
        *,
        model: str,
        effort: str = DEFAULT_JUDGE_EFFORT,
        poll_seconds: float = 30.0,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._poll_seconds = poll_seconds
        self._sleep = sleep

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        if not requests:
            return []
        try:
            batch = await self._client.messages.batches.create(
                requests=[
                    Request(
                        custom_id=request.key,
                        params=build_judge_params(request, model=self._model, effort=self._effort),
                    )
                    for request in requests
                ]
            )
            logger.info("Judge batch %s created with %d requests", batch.id, len(requests))
            while batch.processing_status != "ended":
                await self._sleep(self._poll_seconds)
                batch = await self._client.messages.batches.retrieve(batch.id)
            by_key: dict[str, JudgeOutcome] = {}
            async for item in await self._client.messages.batches.results(batch.id):
                by_key[item.custom_id] = self._outcome(item.custom_id, item.result)
        except APIError as error:
            detail = type(error).__name__
            return [JudgeFailed(key=r.key, reason="api_error", detail=detail) for r in requests]
        return [
            by_key.get(r.key) or JudgeFailed(key=r.key, reason="missing", batch=True)
            for r in requests
        ]

    def _outcome(self, key: str, result: MessageBatchResult) -> JudgeOutcome:
        if isinstance(result, MessageBatchSucceededResult):
            return read_judge_message(key, result.message, model=self._model, batch=True)
        if isinstance(result, MessageBatchErroredResult):
            detail = result.error.error.type
            return JudgeFailed(key=key, reason="api_error", detail=detail, batch=True)
        # Canceled, or expired (not processed within 24 hours)
        return JudgeFailed(key=key, reason=result.type, batch=True)
