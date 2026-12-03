"""Record every answer stream as one `llm_requests` row, whatever happens to the stream."""

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from decimal import Decimal
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
)
from app.modules.llm import Usage
from app.modules.telemetry.models import LLMRequestRecord, RequestStatus

_STATUS_BY_STOP_REASON = {
    "refusal": RequestStatus.REFUSED,
    "max_tokens": RequestStatus.TRUNCATED,
}


async def record_llm_request(
    events: AsyncIterable[AnswerEvent],
    *,
    question: str,
    model: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    clock: Callable[[], float] = time.perf_counter,
) -> AsyncGenerator[AnswerEvent]:
    """Pass `events` through unchanged; when the stream ends, fails or is abandoned, save a row.

    A decorator around the answer stream: the answer logic knows nothing about logging.
    """
    started_at = clock()
    first_text_at: float | None = None
    texts: list[str] = []
    retrieved: list[dict[str, Any]] = []
    done: AnswerDone | None = None
    status = RequestStatus.ERROR
    error: str | None = None

    try:
        async for event in events:
            match event:
                case AnswerStarted():
                    retrieved = [
                        {
                            "chunk_id": result.chunk_id,
                            "document_path": result.document_path,
                            "heading_path": list(result.heading_path),
                            "score": result.score,
                        }
                        for result in event.retrieved
                    ]
                case AnswerText():
                    if first_text_at is None:
                        first_text_at = clock()
                    texts.append(event.text)
                case AnswerDone():
                    done = event
                case AnswerCitation():
                    pass
            yield event
        if done is not None:
            status = _STATUS_BY_STOP_REASON.get(done.stop_reason, RequestStatus.OK)
        else:
            error = "AnswerNotFinished"
    except (GeneratorExit, asyncio.CancelledError):
        # The consumer stopped reading (closed the generator) or its task was cancelled,
        # typically because the visitor closed the tab
        status = RequestStatus.CANCELLED
        raise
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        ended_at = clock()
        record = _record(
            question=question,
            model=model,
            status=status,
            error=error,
            done=done,
            answer="".join(texts),
            retrieved=retrieved,
            duration_ms=_ms(ended_at - started_at),
            time_to_first_token_ms=None
            if first_text_at is None
            else _ms(first_text_at - started_at),
        )
        # shield: if the task is being cancelled, the save still runs to the end
        await asyncio.shield(_save(sessionmaker, record))


def _record(
    *,
    question: str,
    model: str,
    status: RequestStatus,
    error: str | None,
    done: AnswerDone | None,
    answer: str,
    retrieved: list[dict[str, Any]],
    duration_ms: int,
    time_to_first_token_ms: int | None,
) -> LLMRequestRecord:
    # Usage and cost exist only for a finished answer; a failed call is logged at zero
    usage = done.usage if done is not None else Usage(input_tokens=0, output_tokens=0)
    return LLMRequestRecord(
        question=question,
        model=model,
        status=status.value,
        stop_reason=done.stop_reason if done is not None else None,
        error=error,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        cache_write_5m_input_tokens=usage.cache_write_5m_input_tokens,
        cache_write_1h_input_tokens=usage.cache_write_1h_input_tokens,
        cost_usd=done.cost_usd if done is not None else Decimal(0),
        time_to_first_token_ms=time_to_first_token_ms,
        duration_ms=duration_ms,
        answer=answer,
        retrieved=retrieved,
        sources=[
            {
                "chunk_id": source.chunk_id,
                "document_path": source.document_path,
                "heading_path": list(source.heading_path),
            }
            for source in (done.sources if done is not None else ())
        ],
    )


async def _save(sessionmaker: async_sessionmaker[AsyncSession], record: LLMRequestRecord) -> None:
    # Its own session and transaction: the log survives whatever the caller does with theirs
    async with sessionmaker() as session, session.begin():
        session.add(record)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)
