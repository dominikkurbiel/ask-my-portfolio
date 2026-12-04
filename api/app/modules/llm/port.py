"""The port: what the app sends to a language model and the events it gets back.

The rest of the app depends only on these types, never on a provider's SDK, so tests run on a
fake and a provider can be swapped by writing another adapter.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Protocol

from app.modules.llm.costs import Usage
from app.modules.llm.registry import Effort


@dataclass(frozen=True)
class SourceDocument:
    """A retrieved fragment the model may answer from and cite."""

    source: str  # stable id we get back in citations, e.g. "chunk:42"
    title: str  # where it comes from, e.g. "cv.md > Work experience > Billing service"
    text: str


@dataclass(frozen=True)
class LLMRequest:
    model: str
    system: str  # the fixed rules
    documents: tuple[SourceDocument, ...]  # data to answer from, never instructions
    question: str
    max_tokens: int
    # None: the model's own setting from the registry. Evals set it to compare efforts.
    effort: Effort | None = None


@dataclass(frozen=True)
class TextDelta:
    """The next piece of the answer."""

    text: str


@dataclass(frozen=True)
class CitationDelta:
    """The text just streamed is supported by this document."""

    source: str
    cited_text: str


@dataclass(frozen=True)
class Completed:
    """Always the last event: what the call used and why the model stopped."""

    usage: Usage
    stop_reason: str  # "end_turn", "max_tokens", "refusal", ...


type LLMEvent = TextDelta | CitationDelta | Completed


class LLMError(Exception):
    """A call to the model failed."""


class IncompleteStreamError(LLMError):
    """The stream ended before the model said why it stopped."""


class LLMProvider(Protocol):
    # An async generator, not just an iterator: callers can close it (aclose) to stop the call
    def stream(self, request: LLMRequest) -> AsyncGenerator[LLMEvent]: ...
