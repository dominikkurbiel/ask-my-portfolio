"""Adapter for Anthropic's Messages API: builds the request and translates the stream.

Everything Anthropic-specific stays in this file; the rest of the app sees only port types.
"""

from collections.abc import AsyncGenerator, AsyncIterable
from contextlib import aclosing
from typing import NotRequired, TypedDict, cast

from anthropic import APIError, AsyncAnthropic
from anthropic.types import (
    CitationsDelta,
    MessageParam,
    OutputConfigParam,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStreamEvent,
    SearchResultBlockParam,
    TextBlockParam,
    ThinkingConfigParam,
)
from anthropic.types import (
    TextDelta as AnthropicTextDelta,
)
from anthropic.types import Usage as AnthropicUsage

from app.modules.llm.costs import Usage
from app.modules.llm.port import (
    CitationDelta,
    Completed,
    IncompleteStreamError,
    LLMError,
    LLMEvent,
    LLMRequest,
    TextDelta,
)
from app.modules.llm.registry import get_model


class MessageParams(TypedDict):
    model: str
    max_tokens: int
    system: list[TextBlockParam]
    messages: list[MessageParam]
    thinking: NotRequired[ThinkingConfigParam]
    output_config: NotRequired[OutputConfigParam]


def build_message_params(request: LLMRequest) -> MessageParams:
    """The Messages API arguments for a request (without `stream`, which the provider adds).

    Rules, retrieved documents and the question travel in separate places: the rules in
    `system`, the documents as search results the model can cite, the question last. Nothing
    retrieved ever goes into `system`, so text inside a document can't pose as a rule.
    """
    documents: list[SearchResultBlockParam] = [
        {
            "type": "search_result",
            "source": document.source,
            "title": document.title,
            "content": [{"type": "text", "text": document.text}],
            "citations": {"enabled": True},
        }
        for document in request.documents
    ]
    question: TextBlockParam = {"type": "text", "text": request.question}
    params: MessageParams = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        # The rules are the same for every question: cached, later calls read them at 1/10th
        "system": [
            {"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [{"role": "user", "content": [*documents, question]}],
    }
    model = get_model(request.model)
    if model.thinking is not None:
        params["thinking"] = cast(ThinkingConfigParam, dict(model.thinking))
    effort = request.effort or model.effort
    if effort is not None:
        params["output_config"] = cast(OutputConfigParam, {"effort": effort})
    return params


async def translate_events(
    events: AsyncIterable[RawMessageStreamEvent],
) -> AsyncGenerator[LLMEvent]:
    """Turn the SDK's raw stream events into port events, ending with one Completed."""
    start_usage: AnthropicUsage | None = None
    output_tokens = 0
    stop_reason: str | None = None
    # The answer's text so far ends with this character ("" before any text)
    last_char = ""
    block_started = False

    async for event in events:
        if isinstance(event, RawMessageStartEvent):
            # Input and cache tokens are known when the message starts
            start_usage = event.message.usage
        elif isinstance(event, RawContentBlockStartEvent):
            block_started = event.content_block.type == "text"
        elif isinstance(event, RawContentBlockDeltaEvent):
            delta = event.delta
            if isinstance(delta, AnthropicTextDelta):
                text = delta.text
                if not text:
                    continue
                if block_started and _needs_space(last_char, text[0]):
                    text = " " + text
                block_started = False
                last_char = text[-1]
                yield TextDelta(text)
            elif (
                isinstance(delta, CitationsDelta)
                and delta.citation.type == "search_result_location"
            ):
                yield CitationDelta(
                    source=delta.citation.source, cited_text=delta.citation.cited_text
                )
        elif isinstance(event, RawMessageDeltaEvent):
            # Output tokens are cumulative: the last message_delta has the total
            output_tokens = event.usage.output_tokens
            if event.delta.stop_reason is not None:
                stop_reason = event.delta.stop_reason

    if stop_reason is None:
        raise IncompleteStreamError("The stream ended before the model finished its answer")
    yield Completed(usage=_usage(start_usage, output_tokens), stop_reason=stop_reason)


# No space after an opening bracket or quote, none before closing punctuation
_NO_SPACE_AFTER = "([{\"'„«"
_NO_SPACE_BEFORE = ".,;:!?)]}…\"'”»"


def _needs_space(last_char: str, first_char: str) -> bool:
    """Whether two text blocks need a space between them.

    With citations Claude splits an answer into text blocks (a cited claim is a block of its
    own), and a block often starts without the space that separates it from the previous one.
    """
    return bool(last_char) and not (
        last_char.isspace()
        or first_char.isspace()
        or last_char in _NO_SPACE_AFTER
        or first_char in _NO_SPACE_BEFORE
    )


def usage_from_anthropic(usage: AnthropicUsage) -> Usage:
    """Port usage from a finished (not streamed) message's usage."""
    return _usage(usage, usage.output_tokens)


def _usage(start: AnthropicUsage | None, output_tokens: int) -> Usage:
    if start is None:
        return Usage(input_tokens=0, output_tokens=output_tokens)
    if start.cache_creation is not None:
        write_5m = start.cache_creation.ephemeral_5m_input_tokens
        write_1h = start.cache_creation.ephemeral_1h_input_tokens
    else:
        # No breakdown by lifetime: the default cache lifetime is 5 minutes
        write_5m, write_1h = start.cache_creation_input_tokens or 0, 0
    return Usage(
        input_tokens=start.input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=start.cache_read_input_tokens or 0,
        cache_write_5m_input_tokens=write_5m,
        cache_write_1h_input_tokens=write_1h,
    )


class AnthropicProvider:
    def __init__(self, client: AsyncAnthropic) -> None:
        self.client = client

    async def stream(self, request: LLMRequest) -> AsyncGenerator[LLMEvent]:
        try:
            response = await self.client.messages.create(
                **build_message_params(request), stream=True
            )
            # The SDK stream holds an open HTTP response: `async with` closes it when we stop,
            # also when our consumer closes early, so Anthropic stops generating (and billing)
            async with response as events, aclosing(translate_events(events)) as translated:
                async for event in translated:
                    yield event
        except APIError as error:
            # SDK errors (timeouts, rate limits, connection, 5xx) leave the adapter as the
            # port's LLMError: callers never import anthropic. The SDK error stays as __cause__.
            raise LLMError(type(error).__name__) from error
