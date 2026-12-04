from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import replace
from types import TracebackType
from typing import Self, cast

import anthropic
import httpx2
import pytest
from anthropic import AsyncAnthropic
from anthropic.types import (
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RawMessageStopEvent,
    RawMessageStreamEvent,
)

from app.modules.llm import (
    CitationDelta,
    Completed,
    IncompleteStreamError,
    LLMError,
    LLMEvent,
    LLMProvider,
    LLMRequest,
    SourceDocument,
    TextDelta,
    Usage,
)
from app.modules.llm.providers.anthropic import (
    AnthropicProvider,
    build_message_params,
    translate_events,
)

MODEL = "claude-haiku-5-5"
SYSTEM = "You answer questions about Jane Doe using only the documents."


def _request(
    documents: tuple[SourceDocument, ...] = (),
    question: str = "What did Jane build?",
    system: str = SYSTEM,
    model: str = MODEL,
) -> LLMRequest:
    return LLMRequest(
        model=model,
        system=system,
        documents=documents,
        question=question,
        max_tokens=1024,
    )


CV_DOC = SourceDocument(
    source="chunk:42",
    title="cv.md > Work experience > Billing service",
    text="Jane built a billing service in Python.",
)
README_DOC = SourceDocument(
    source="chunk:7",
    title="README.md > Overview",
    text="A tool for parsing invoices.",
)


# SDK event builders (real SDK models, validated from realistic payloads)


def _message_start(
    input_tokens: int = 100,
    cache_read: int | None = 0,
    cache_creation_tokens: int | None = 0,
    cache_creation: dict[str, int] | None = None,
) -> RawMessageStreamEvent:
    return RawMessageStartEvent.model_validate(
        {
            "type": "message_start",
            "message": {
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 1,
                    "cache_read_input_tokens": cache_read,
                    "cache_creation_input_tokens": cache_creation_tokens,
                    "cache_creation": cache_creation,
                },
            },
        }
    )


def _text_block_start(index: int = 0) -> RawMessageStreamEvent:
    return RawContentBlockStartEvent.model_validate(
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": "", "citations": None},
        }
    )


def _text(text: str, index: int = 0) -> RawMessageStreamEvent:
    return RawContentBlockDeltaEvent.model_validate(
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        }
    )


def _search_citation(source: str, cited_text: str, index: int = 0) -> RawMessageStreamEvent:
    return RawContentBlockDeltaEvent.model_validate(
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {
                "type": "citations_delta",
                "citation": {
                    "type": "search_result_location",
                    "source": source,
                    "title": "cv.md > Work experience",
                    "cited_text": cited_text,
                    "search_result_index": 0,
                    "start_block_index": 0,
                    "end_block_index": 1,
                },
            },
        }
    )


def _char_citation(cited_text: str, index: int = 0) -> RawMessageStreamEvent:
    return RawContentBlockDeltaEvent.model_validate(
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {
                "type": "citations_delta",
                "citation": {
                    "type": "char_location",
                    "cited_text": cited_text,
                    "document_index": 0,
                    "document_title": "Some document",
                    "start_char_index": 0,
                    "end_char_index": len(cited_text),
                },
            },
        }
    )


def _block_stop(index: int = 0) -> RawMessageStreamEvent:
    return RawContentBlockStopEvent.model_validate({"type": "content_block_stop", "index": index})


def _message_delta(
    output_tokens: int, stop_reason: str | None = "end_turn"
) -> RawMessageStreamEvent:
    return RawMessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        }
    )


def _message_stop() -> RawMessageStreamEvent:
    return RawMessageStopEvent.model_validate({"type": "message_stop"})


async def _aiter(events: Iterable[RawMessageStreamEvent]) -> AsyncIterator[RawMessageStreamEvent]:
    for event in events:
        yield event


async def _translate(events: Iterable[RawMessageStreamEvent]) -> list[LLMEvent]:
    return [event async for event in translate_events(_aiter(events))]


def _full_stream(*middle: RawMessageStreamEvent) -> list[RawMessageStreamEvent]:
    return [
        _message_start(),
        _text_block_start(),
        *middle,
        _block_stop(),
        _message_delta(output_tokens=20),
        _message_stop(),
    ]


# build_message_params


def test_params_contain_model_and_max_tokens_from_request() -> None:
    params = build_message_params(_request())

    assert params["model"] == MODEL
    assert params["max_tokens"] == 1024


def test_params_do_not_set_stream() -> None:
    params = build_message_params(_request())

    assert "stream" not in params


def test_params_system_is_one_cached_text_block() -> None:
    params = build_message_params(_request(system=SYSTEM))

    assert params["system"] == [
        {"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}
    ]


def test_params_messages_is_one_user_message_with_documents_then_question() -> None:
    params = build_message_params(_request(documents=(CV_DOC, README_DOC)))

    assert params["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "search_result",
                    "source": "chunk:42",
                    "title": "cv.md > Work experience > Billing service",
                    "content": [
                        {"type": "text", "text": "Jane built a billing service in Python."}
                    ],
                    "citations": {"enabled": True},
                },
                {
                    "type": "search_result",
                    "source": "chunk:7",
                    "title": "README.md > Overview",
                    "content": [{"type": "text", "text": "A tool for parsing invoices."}],
                    "citations": {"enabled": True},
                },
                {"type": "text", "text": "What did Jane build?"},
            ],
        }
    ]


def test_params_without_documents_send_only_the_question() -> None:
    params = build_message_params(_request(documents=(), question="Kim jest Jane?"))

    assert params["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Kim jest Jane?"}]}
    ]


def test_params_never_put_retrieved_text_into_system() -> None:
    params = build_message_params(_request(documents=(CV_DOC,)))

    assert CV_DOC.text not in repr(params["system"])
    assert CV_DOC.title not in repr(params["system"])


def test_params_pass_polish_characters_unchanged() -> None:
    doc = SourceDocument(
        source="chunk:9",
        title="o-mnie.md > Doświadczenie",
        text="Zażółć gęślą jaźń — Łódź, Kraków.",
    )
    request = _request(
        documents=(doc,),
        question="Gdzie pracowała Jane? Źródła proszę.",
        system="Odpowiadaj po polsku, żadnych zmyśleń.",
    )

    params = build_message_params(request)

    assert params["system"] == [
        {
            "type": "text",
            "text": "Odpowiadaj po polsku, żadnych zmyśleń.",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert params["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "search_result",
                    "source": "chunk:9",
                    "title": "o-mnie.md > Doświadczenie",
                    "content": [{"type": "text", "text": "Zażółć gęślą jaźń — Łódź, Kraków."}],
                    "citations": {"enabled": True},
                },
                {"type": "text", "text": "Gdzie pracowała Jane? Źródła proszę."},
            ],
        }
    ]


def test_params_do_not_modify_the_request() -> None:
    request = _request(documents=(CV_DOC,))
    snapshot = _request(documents=(CV_DOC,))

    build_message_params(request)

    assert request == snapshot


# translate_events: deltas


async def test_text_delta_becomes_text_delta() -> None:
    events = await _translate(_full_stream(_text("Jane built ")))

    assert events[0] == TextDelta(text="Jane built ")


async def test_search_result_citation_becomes_citation_delta() -> None:
    stream = _full_stream(_search_citation("chunk:42", "Jane built a billing service."))

    events = await _translate(stream)

    assert events[0] == CitationDelta(source="chunk:42", cited_text="Jane built a billing service.")


async def test_citations_of_other_kinds_are_ignored() -> None:
    stream = _full_stream(_text("Hi"), _char_citation("some text"))

    events = await _translate(stream)

    assert [e for e in events if not isinstance(e, Completed)] == [TextDelta(text="Hi")]


async def test_stream_without_deltas_yields_only_completed() -> None:
    events = await _translate(_full_stream())

    assert len(events) == 1
    assert isinstance(events[0], Completed)


async def test_text_and_citation_order_is_preserved() -> None:
    stream = _full_stream(
        _text("Jane "),
        _search_citation("chunk:42", "billing service"),
        _text("built "),
        _search_citation("chunk:7", "invoices"),
        _text("tools."),
    )

    events = await _translate(stream)

    assert events[:-1] == [
        TextDelta(text="Jane "),
        CitationDelta(source="chunk:42", cited_text="billing service"),
        TextDelta(text="built "),
        CitationDelta(source="chunk:7", cited_text="invoices"),
        TextDelta(text="tools."),
    ]


async def test_polish_text_passes_through_unchanged() -> None:
    events = await _translate(_full_stream(_text("Zażółć gęślą jaźń")))

    assert events[0] == TextDelta(text="Zażółć gęślą jaźń")


# translate_events: Completed


async def test_exactly_one_completed_is_yielded_last() -> None:
    events = await _translate(_full_stream(_text("a"), _text("b")))

    completed = [e for e in events if isinstance(e, Completed)]
    assert len(completed) == 1
    assert events[-1] is completed[0]


async def test_completed_usage_combines_message_start_and_message_delta() -> None:
    stream = [
        _message_start(
            input_tokens=1200,
            cache_read=3000,
            cache_creation_tokens=500,
            cache_creation={"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 200},
        ),
        _text("Answer"),
        _message_delta(output_tokens=85),
        _message_stop(),
    ]

    events = await _translate(stream)

    assert events[-1] == Completed(
        usage=Usage(
            input_tokens=1200,
            output_tokens=85,
            cache_read_input_tokens=3000,
            cache_write_5m_input_tokens=300,
            cache_write_1h_input_tokens=200,
        ),
        stop_reason="end_turn",
    )


async def test_completed_uses_output_tokens_of_the_last_message_delta() -> None:
    stream = [
        _message_start(input_tokens=10),
        _text("a"),
        _message_delta(output_tokens=5, stop_reason=None),
        _text("b"),
        _message_delta(output_tokens=42, stop_reason="end_turn"),
        _message_stop(),
    ]

    events = await _translate(stream)

    completed = events[-1]
    assert isinstance(completed, Completed)
    assert completed.usage.output_tokens == 42


async def test_completed_does_not_take_output_tokens_from_message_start() -> None:
    stream = [_message_start(input_tokens=10), _message_delta(output_tokens=0), _message_stop()]

    events = await _translate(stream)

    completed = events[-1]
    assert isinstance(completed, Completed)
    assert completed.usage.output_tokens == 0


@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens", "refusal"])
async def test_completed_carries_the_stop_reason(stop_reason: str) -> None:
    stream = [_message_start(), _message_delta(output_tokens=3, stop_reason=stop_reason)]

    events = await _translate(stream)

    completed = events[-1]
    assert isinstance(completed, Completed)
    assert completed.stop_reason == stop_reason


async def test_cache_creation_without_breakdown_counts_as_5_minute_writes() -> None:
    stream = [
        _message_start(input_tokens=50, cache_creation_tokens=700, cache_creation=None),
        _message_delta(output_tokens=9),
        _message_stop(),
    ]

    events = await _translate(stream)

    completed = events[-1]
    assert isinstance(completed, Completed)
    assert completed.usage.cache_write_5m_input_tokens == 700
    assert completed.usage.cache_write_1h_input_tokens == 0


async def test_none_cache_counts_are_treated_as_zero() -> None:
    stream = [
        _message_start(input_tokens=50, cache_read=None, cache_creation_tokens=None),
        _message_delta(output_tokens=9),
        _message_stop(),
    ]

    events = await _translate(stream)

    assert events[-1] == Completed(
        usage=Usage(input_tokens=50, output_tokens=9),
        stop_reason="end_turn",
    )


# translate_events: incomplete streams


async def test_stream_without_message_delta_raises_after_yielding_deltas() -> None:
    stream = [_message_start(), _text_block_start(), _text("Partial"), _block_stop()]
    received: list[LLMEvent] = []

    with pytest.raises(IncompleteStreamError):
        async for event in translate_events(_aiter(stream)):
            received.append(event)

    assert received == [TextDelta(text="Partial")]


async def test_stream_whose_message_delta_has_no_stop_reason_raises() -> None:
    stream = [_message_start(), _text("Partial"), _message_delta(output_tokens=4, stop_reason=None)]

    with pytest.raises(IncompleteStreamError):
        await _translate(stream)


async def test_empty_stream_raises_incomplete_stream_error() -> None:
    with pytest.raises(IncompleteStreamError):
        await _translate([])


# AnthropicProvider


class _StubStream:
    """Like the SDK's AsyncStream: async-iterable and an async context manager that closes it.

    `error`, if given, is raised after the events, like a connection dropping mid-answer.
    """

    def __init__(
        self, events: list[RawMessageStreamEvent], *, error: Exception | None = None
    ) -> None:
        self._events = events
        self._error = error
        self.closed = False

    def __aiter__(self) -> AsyncIterator[RawMessageStreamEvent]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[RawMessageStreamEvent]:
        for event in self._events:
            yield event
        if self._error is not None:
            raise self._error

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.closed = True


class _StubMessages:
    def __init__(
        self,
        events: list[RawMessageStreamEvent],
        *,
        create_error: Exception | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self._events = events
        self._create_error = create_error
        self._stream_error = stream_error
        self.calls: list[dict[str, object]] = []
        self.streams: list[_StubStream] = []

    async def create(self, **kwargs: object) -> _StubStream:
        self.calls.append(kwargs)
        if self._create_error is not None:
            raise self._create_error
        stream = _StubStream(self._events, error=self._stream_error)
        self.streams.append(stream)
        return stream


class _StubClient:
    def __init__(
        self,
        events: list[RawMessageStreamEvent],
        *,
        create_error: Exception | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self.messages = _StubMessages(events, create_error=create_error, stream_error=stream_error)


async def test_provider_calls_create_once_with_params_and_stream_true() -> None:
    stub = _StubClient(_full_stream(_text("Hi")))
    provider = AnthropicProvider(cast(AsyncAnthropic, stub))
    request = _request(documents=(CV_DOC,))

    [event async for event in provider.stream(request)]

    assert stub.messages.calls == [{**build_message_params(request), "stream": True}]


async def test_provider_yields_translated_events() -> None:
    stream = [
        _message_start(input_tokens=200, cache_read=1000),
        _text_block_start(),
        _text("Jane built a billing service"),
        _search_citation("chunk:42", "Jane built a billing service in Python."),
        _block_stop(),
        _message_delta(output_tokens=12),
        _message_stop(),
    ]
    provider = AnthropicProvider(cast(AsyncAnthropic, _StubClient(stream)))

    events = [event async for event in provider.stream(_request(documents=(CV_DOC,)))]

    assert events == [
        TextDelta(text="Jane built a billing service"),
        CitationDelta(source="chunk:42", cited_text="Jane built a billing service in Python."),
        Completed(
            usage=Usage(input_tokens=200, output_tokens=12, cache_read_input_tokens=1000),
            stop_reason="end_turn",
        ),
    ]


def test_provider_satisfies_the_llm_provider_protocol() -> None:
    provider: LLMProvider = AnthropicProvider(cast(AsyncAnthropic, _StubClient([])))

    assert callable(provider.stream)


# AnthropicProvider: the SDK stream is always closed (no connection left open)


async def test_provider_closes_the_sdk_stream_after_it_is_fully_consumed() -> None:
    stub = _StubClient(_full_stream(_text("Hi")))
    provider = AnthropicProvider(cast(AsyncAnthropic, stub))

    [event async for event in provider.stream(_request())]

    (sdk_stream,) = stub.messages.streams
    assert sdk_stream.closed


async def test_provider_closes_the_sdk_stream_when_the_consumer_closes_early() -> None:
    stub = _StubClient(_full_stream(_text("Hi"), _text(" there")))
    provider = AnthropicProvider(cast(AsyncAnthropic, stub))
    events = provider.stream(_request())

    await anext(events)
    await events.aclose()

    (sdk_stream,) = stub.messages.streams
    assert sdk_stream.closed


# AnthropicProvider: SDK failures become LLMError (the rest of the app never sees the SDK)

_API_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _connection_error() -> Exception:
    return anthropic.APIConnectionError(request=_API_REQUEST)


def _timeout_error() -> Exception:
    return anthropic.APITimeoutError(request=_API_REQUEST)


def _rate_limit_error() -> Exception:
    return anthropic.RateLimitError(
        "rate limited", response=httpx2.Response(429, request=_API_REQUEST), body=None
    )


SDK_ERRORS = pytest.mark.parametrize(
    "make_error",
    [_connection_error, _timeout_error, _rate_limit_error],
    ids=["APIConnectionError", "APITimeoutError", "RateLimitError"],
)


@SDK_ERRORS
async def test_sdk_error_from_create_is_raised_as_llm_error_caused_by_it(
    make_error: Callable[[], Exception],
) -> None:
    sdk_error = make_error()
    provider = AnthropicProvider(cast(AsyncAnthropic, _StubClient([], create_error=sdk_error)))

    with pytest.raises(LLMError) as raised:
        [event async for event in provider.stream(_request())]

    assert raised.value.__cause__ is sdk_error


@SDK_ERRORS
async def test_sdk_error_while_streaming_is_raised_as_llm_error_caused_by_it(
    make_error: Callable[[], Exception],
) -> None:
    sdk_error = make_error()
    events = [_message_start(), _text_block_start(), _text("Jane built")]
    provider = AnthropicProvider(cast(AsyncAnthropic, _StubClient(events, stream_error=sdk_error)))
    received: list[LLMEvent] = []

    with pytest.raises(LLMError) as raised:
        async for event in provider.stream(_request()):
            received.append(event)

    assert raised.value.__cause__ is sdk_error
    assert received == [TextDelta(text="Jane built")]


async def test_sdk_stream_is_closed_when_streaming_fails() -> None:
    stub = _StubClient([_message_start()], stream_error=_connection_error())
    provider = AnthropicProvider(cast(AsyncAnthropic, stub))

    with pytest.raises(LLMError):
        [event async for event in provider.stream(_request())]

    (sdk_stream,) = stub.messages.streams
    assert sdk_stream.closed


async def test_non_sdk_error_from_create_is_not_wrapped() -> None:
    error = ValueError("a bug, not an API failure")
    provider = AnthropicProvider(cast(AsyncAnthropic, _StubClient([], create_error=error)))

    with pytest.raises(ValueError) as raised:
        [event async for event in provider.stream(_request())]

    assert raised.value is error


async def test_non_sdk_error_while_streaming_is_not_wrapped() -> None:
    error = ValueError("a bug, not an API failure")
    provider = AnthropicProvider(
        cast(AsyncAnthropic, _StubClient([_message_start()], stream_error=error))
    )

    with pytest.raises(ValueError) as raised:
        [event async for event in provider.stream(_request())]

    assert raised.value is error


async def test_incomplete_stream_is_still_an_incomplete_stream_error() -> None:
    provider = AnthropicProvider(cast(AsyncAnthropic, _StubClient([_message_start()])))

    with pytest.raises(IncompleteStreamError):
        [event async for event in provider.stream(_request())]


# Thinking and effort, per model (measured: Haiku spent ~850 of 1024 output tokens thinking
# before a ~100-token answer and the answer was cut off)


def test_haiku_requests_turn_thinking_off_at_low_effort() -> None:
    # Measured again on Haiku 5.5: "disabled" alone still produced a thinking block (~600 of
    # 780 output tokens); low effort is what removed it
    params = build_message_params(_request(model="claude-haiku-5-5"))

    assert params.get("thinking") == {"type": "disabled"}
    assert params.get("output_config") == {"effort": "low"}


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5"])
def test_models_that_cannot_turn_thinking_off_ask_for_low_effort(model: str) -> None:
    params = build_message_params(_request(model=model))

    assert params.get("output_config") == {"effort": "low"}
    assert "thinking" not in params


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5-5"])
def test_an_effort_in_the_request_overrides_the_models_own(model: str) -> None:
    params = build_message_params(replace(_request(model=model), effort="medium"))

    assert params.get("output_config") == {"effort": "medium"}


def test_an_effort_override_keeps_haikus_thinking_off() -> None:
    params = build_message_params(replace(_request(model="claude-haiku-5-5"), effort="high"))

    assert params.get("thinking") == {"type": "disabled"}


# Joining text blocks: with citations, Claude splits its answer into several text blocks (a
# cited claim is a block of its own). Measured: "…a software house" + "He has worked…" was
# shown as "software houseHe has…", because blocks were joined with nothing between them.


def _blocks(*blocks: str) -> list[RawMessageStreamEvent]:
    events: list[RawMessageStreamEvent] = [_message_start()]
    for index, text in enumerate(blocks):
        events += [_text_block_start(index), _text(text, index), _block_stop(index)]
    return [*events, _message_delta(output_tokens=20), _message_stop()]


def _joined(events: list[LLMEvent]) -> str:
    return "".join(event.text for event in events if isinstance(event, TextDelta))


async def test_text_blocks_are_joined_with_a_space() -> None:
    events = await _translate(_blocks("Pracował w software house", "He has worked in teams"))

    assert _joined(events) == "Pracował w software house He has worked in teams"


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("Jane built ", "a billing service", "Jane built a billing service"),
        ("Jane built", " a billing service", "Jane built a billing service"),
        ("First paragraph.\n\n", "Second paragraph", "First paragraph.\n\nSecond paragraph"),
        ("Jane built a billing service", ".", "Jane built a billing service."),
        ("Jane built a billing service", ", in Python", "Jane built a billing service, in Python"),
        ("Two things (React", ") and Python", "Two things (React) and Python"),
    ],
)
async def test_no_space_is_added_where_there_already_is_one_or_before_punctuation(
    first: str, second: str, expected: str
) -> None:
    events = await _translate(_blocks(first, second))

    assert _joined(events) == expected


async def test_the_first_text_block_gets_no_leading_space() -> None:
    events = await _translate(_blocks("Jane built a billing service"))

    assert _joined(events) == "Jane built a billing service"


async def test_a_new_block_after_an_empty_block_still_gets_a_space() -> None:
    events = await _translate(_blocks("Jane built", "", "a billing service"))

    assert _joined(events) == "Jane built a billing service"
