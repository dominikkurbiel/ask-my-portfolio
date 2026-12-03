import dataclasses
from collections.abc import AsyncGenerator, Callable
from typing import get_origin, get_type_hints

import pytest

from app.modules.llm import (
    CitationDelta,
    Completed,
    FakeLLMProvider,
    IncompleteStreamError,
    LLMError,
    LLMEvent,
    LLMProvider,
    LLMRequest,
    SourceDocument,
    TextDelta,
    Usage,
)

ZERO_USAGE = Usage(input_tokens=0, output_tokens=0)


def _request(question: str = "What did Jane build?") -> LLMRequest:
    return LLMRequest(
        model="claude-haiku-5-5",
        system="Answer only from the documents.",
        documents=(
            SourceDocument(
                source="chunk:1",
                title="cv.md > Work experience",
                text="Jane built a billing service.",
            ),
        ),
        question=question,
        max_tokens=512,
    )


async def _collect(provider: LLMProvider, request: LLMRequest) -> list[LLMEvent]:
    return [event async for event in provider.stream(request)]


# Fake: given events


async def test_fake_yields_given_events_in_order() -> None:
    events: list[LLMEvent] = [
        TextDelta(text="Jane "),
        CitationDelta(source="chunk:1", cited_text="Jane built a billing service."),
        TextDelta(text="built billing."),
        Completed(usage=Usage(input_tokens=100, output_tokens=7), stop_reason="end_turn"),
    ]
    provider = FakeLLMProvider(events)

    received = await _collect(provider, _request())

    assert received == events


async def test_fake_records_the_request_it_received() -> None:
    provider = FakeLLMProvider()
    request = _request()

    await _collect(provider, request)

    assert provider.requests == [request]


async def test_fake_records_every_request_in_order_across_calls() -> None:
    provider = FakeLLMProvider()
    first = _request("Pierwsze pytanie: gdzie pracowała?")
    second = _request("Second question?")

    await _collect(provider, first)
    await _collect(provider, second)

    assert provider.requests == [first, second]


async def test_fake_yields_same_events_on_every_call() -> None:
    events: list[LLMEvent] = [
        TextDelta(text="Zażółć gęślą jaźń"),
        Completed(usage=ZERO_USAGE, stop_reason="end_turn"),
    ]
    provider = FakeLLMProvider(events)

    first = await _collect(provider, _request())
    second = await _collect(provider, _request())

    assert first == events
    assert second == events


async def test_fake_starts_with_no_recorded_requests() -> None:
    provider = FakeLLMProvider()

    assert provider.requests == []


# Fake: default events


async def test_fake_default_events_are_one_non_empty_text_delta_then_completed() -> None:
    provider = FakeLLMProvider()

    received = await _collect(provider, _request())

    assert len(received) == 2
    text, completed = received
    assert isinstance(text, TextDelta)
    assert text.text != ""
    assert isinstance(completed, Completed)


async def test_fake_default_completed_has_zero_usage_and_end_turn() -> None:
    provider = FakeLLMProvider()

    received = await _collect(provider, _request())

    last = received[-1]
    assert last == Completed(usage=ZERO_USAGE, stop_reason="end_turn")


# Fake: error


async def test_fake_with_error_yields_given_events_then_raises() -> None:
    events: list[LLMEvent] = [TextDelta(text="Partial "), TextDelta(text="answer")]
    error = LLMError("upstream overloaded")
    provider = FakeLLMProvider(events, error=error)
    received: list[LLMEvent] = []

    with pytest.raises(LLMError) as excinfo:
        async for event in provider.stream(_request()):
            received.append(event)

    assert received == events
    assert excinfo.value is error


async def test_fake_with_error_and_no_events_raises_immediately() -> None:
    provider = FakeLLMProvider([], error=IncompleteStreamError("no stop reason"))
    received: list[LLMEvent] = []

    with pytest.raises(IncompleteStreamError):
        async for event in provider.stream(_request()):
            received.append(event)

    assert received == []


async def test_fake_with_error_still_records_the_request() -> None:
    provider = FakeLLMProvider([], error=LLMError("boom"))
    request = _request()

    with pytest.raises(LLMError):
        await _collect(provider, request)

    assert provider.requests == [request]


async def test_fake_can_raise_any_exception_type() -> None:
    provider = FakeLLMProvider([], error=TimeoutError("slow"))

    with pytest.raises(TimeoutError):
        await _collect(provider, _request())


# Protocol


def test_fake_satisfies_the_llm_provider_protocol() -> None:
    provider: LLMProvider = FakeLLMProvider()

    assert callable(provider.stream)


# Value types


@pytest.mark.parametrize(
    ("make", "field", "value"),
    [
        (lambda: SourceDocument(source="chunk:1", title="t", text="x"), "text", "y"),
        (_request, "question", "changed"),
        (lambda: TextDelta(text="a"), "text", "b"),
        (lambda: CitationDelta(source="chunk:1", cited_text="a"), "source", "chunk:2"),
        (lambda: Completed(usage=ZERO_USAGE, stop_reason="end_turn"), "stop_reason", "x"),
    ],
    ids=["SourceDocument", "LLMRequest", "TextDelta", "CitationDelta", "Completed"],
)
def test_request_and_event_types_are_frozen(
    make: Callable[[], object], field: str, value: object
) -> None:
    instance = make()

    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, field, value)


def test_request_and_event_types_compare_by_value() -> None:
    assert TextDelta(text="ą") == TextDelta(text="ą")
    assert _request() == _request()


# Errors


def test_incomplete_stream_error_is_an_llm_error() -> None:
    assert issubclass(IncompleteStreamError, LLMError)


def test_llm_error_is_an_exception() -> None:
    assert issubclass(LLMError, Exception)


# Streams are async generators: a consumer can close them, and closing reaches the provider


def test_protocol_stream_returns_an_async_generator_of_events() -> None:
    hints = get_type_hints(LLMProvider.stream)

    assert get_origin(hints["return"]) is AsyncGenerator


async def test_fake_stream_can_be_closed_early() -> None:
    provider = FakeLLMProvider([TextDelta(text="a"), TextDelta(text="b")])
    stream = provider.stream(_request())

    await anext(stream)
    await stream.aclose()

    with pytest.raises(StopAsyncIteration):
        await anext(stream)
