"""The answer use case: question → retrieved chunks → model → cited, priced answer events."""

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import assert_never

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.answering.prompt import DEFAULT_MAX_TOKENS, build_request
from app.modules.embeddings import Embedder
from app.modules.llm import (
    DEFAULT_MODEL,
    CitationDelta,
    Completed,
    LLMProvider,
    LLMRequest,
    TextDelta,
    Usage,
    cost_usd,
    estimate_max_cost_usd,
)
from app.modules.retrieval import DEFAULT_LIMIT, SearchResult, search_chunks


@dataclass(frozen=True)
class Source:
    """A CV section the answer cites: what the interface links to."""

    chunk_id: int
    document_path: str
    heading_path: tuple[str, ...]


@dataclass(frozen=True)
class AnswerStarted:
    """Always the first event: the chunks sent to the model (for telemetry and debugging)."""

    retrieved: tuple[SearchResult, ...]
    # The request's cost ceiling: what telemetry logs if the call never reports its usage
    max_cost_usd: Decimal


@dataclass(frozen=True)
class AnswerText:
    text: str


@dataclass(frozen=True)
class AnswerCitation:
    source: Source
    cited_text: str


@dataclass(frozen=True)
class AnswerDone:
    """Always the last event of a finished answer."""

    model: str
    usage: Usage
    cost_usd: Decimal
    stop_reason: str
    sources: tuple[Source, ...]  # each cited source once, in order of first citation


type AnswerEvent = AnswerStarted | AnswerText | AnswerCitation | AnswerDone


async def answer(
    question: str,
    *,
    session: AsyncSession,
    embedder: Embedder,
    llm: LLMProvider,
    owner_name: str,
    owner_rules: str = "",
    model: str = DEFAULT_MODEL,
    limit: int = DEFAULT_LIMIT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    before_model_call: Callable[[LLMRequest], Awaitable[None]] | None = None,
) -> AsyncIterator[AnswerEvent]:
    """Stream an answer to `question`, citing only the chunks that were retrieved for it.

    `before_model_call` sees the exact request that is about to be sent and can stop it by
    raising (e.g. the daily budget check): then nothing is yielded and the model isn't called.
    """
    results = await search_chunks(session, embedder, question, limit=limit)
    request = build_request(
        question,
        results,
        model=model,
        owner_name=owner_name,
        owner_rules=owner_rules,
        max_tokens=max_tokens,
    )

    # Grounding check: the only citable sources are the exact ids we sent. Anything else the
    # model returns (an unknown id, a URL...) is dropped, so the interface can only ever link
    # to sections we retrieved ourselves.
    allowed = {
        document.source: Source(result.chunk_id, result.document_path, result.heading_path)
        for document, result in zip(request.documents, results, strict=True)
    }
    cited: dict[str, Source] = {}  # insertion-ordered: first citation first

    if before_model_call is not None:
        await before_model_call(request)

    yield AnswerStarted(retrieved=tuple(results), max_cost_usd=estimate_max_cost_usd(request))

    async for event in llm.stream(request):
        match event:
            case TextDelta():
                yield AnswerText(event.text)
            case CitationDelta():
                source = allowed.get(event.source)
                if source is None:
                    continue
                cited.setdefault(event.source, source)
                yield AnswerCitation(source, event.cited_text)
            case Completed():
                yield AnswerDone(
                    model=model,
                    usage=event.usage,
                    cost_usd=cost_usd(model, event.usage),
                    stop_reason=event.stop_reason,
                    sources=tuple(cited.values()),
                )
            case _:
                # pyright reports this line if a new event type is added and not handled here
                assert_never(event)
