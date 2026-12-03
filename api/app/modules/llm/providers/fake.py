"""A fake LLM provider for tests: replays scripted events, no network and no cost."""

from collections.abc import AsyncGenerator, Sequence

from app.modules.llm.costs import Usage
from app.modules.llm.port import Completed, LLMEvent, LLMRequest, TextDelta

DEFAULT_EVENTS: tuple[LLMEvent, ...] = (
    TextDelta("This is a fake answer."),
    Completed(Usage(input_tokens=0, output_tokens=0), stop_reason="end_turn"),
)


class FakeLLMProvider:
    def __init__(
        self, events: Sequence[LLMEvent] = DEFAULT_EVENTS, *, error: Exception | None = None
    ) -> None:
        self._events = tuple(events)
        self._error = error
        self.requests: list[LLMRequest] = []

    async def stream(self, request: LLMRequest) -> AsyncGenerator[LLMEvent]:
        self.requests.append(request)
        for event in self._events:
            yield event
        if self._error is not None:
            # Like a connection that drops after part of the answer was streamed
            raise self._error
