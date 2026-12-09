"""Record every answer stream as one `llm_requests` row, whatever happens to the stream."""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from decimal import ROUND_CEILING, Decimal
from typing import Any

import anyio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
)
from app.modules.llm import Usage
from app.modules.privacy import mask_personal_data
from app.modules.telemetry.models import LLMRequestRecord, RequestOrigin, RequestStatus

logger = logging.getLogger(__name__)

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
    rejected: tuple[type[BaseException], ...] = (),
    request_id: uuid.UUID | None = None,
    origin: RequestOrigin = RequestOrigin.CHAT,
    conversation_id: int | None = None,
) -> AsyncGenerator[AnswerEvent]:
    """Pass `events` through unchanged; when the stream ends, fails or is abandoned, save a row.

    A decorator around the answer stream: the answer logic knows nothing about logging.
    `rejected`: exception types that mean "stopped on purpose" (the guardrails), stored as
    status "rejected" rather than "error". Passed in, so telemetry doesn't import guardrails.
    `request_id`: stored as the row's public id, so the caller can refer to the answer later
    (a random one when not given). `origin`: who asked (a visitor, or an eval run).
    `conversation_id`: the visitor's chat the question belongs to (None outside the chat).
    """
    started_at = clock()
    first_text_at: float | None = None
    texts: list[str] = []
    retrieved: list[dict[str, Any]] = []
    # Set once the model is about to be called: its cost ceiling
    max_cost_usd: Decimal | None = None
    done: AnswerDone | None = None
    status = RequestStatus.ERROR
    error: str | None = None

    try:
        async for event in events:
            match event:
                case AnswerStarted():
                    max_cost_usd = event.max_cost_usd
                    retrieved = [
                        {
                            "chunk_id": result.chunk_id,
                            "document_path": result.document_path,
                            "heading_path": list(result.heading_path),
                            "score": result.score,
                            "pinned": result.pinned,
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
        # typically because the visitor closed the tab. If the answer had already finished,
        # it was delivered: keep its real status.
        status = (
            _STATUS_BY_STOP_REASON.get(done.stop_reason, RequestStatus.OK)
            if done is not None
            else RequestStatus.CANCELLED
        )
        raise
    except Exception as exc:
        status = RequestStatus.REJECTED if isinstance(exc, rejected) else RequestStatus.ERROR
        error = _error_name(exc)
        raise
    finally:
        # Close the stream we wrap now (and through it the model call), not whenever the
        # garbage collector gets to it
        if isinstance(events, AsyncGenerator):
            await events.aclose()
        ended_at = clock()
        record = _record(
            public_id=request_id or uuid.uuid4(),
            origin=origin,
            conversation_id=conversation_id,
            question=question,
            model=model,
            status=status,
            error=error,
            done=done,
            max_cost_usd=max_cost_usd,
            answer="".join(texts),
            retrieved=retrieved,
            duration_ms=_ms(ended_at - started_at),
            time_to_first_token_ms=None
            if first_text_at is None
            else _ms(first_text_at - started_at),
        )
        try:
            # A shielded cancel scope: if the request is being cancelled (the visitor left),
            # the save still runs to the end. Under anyio (Starlette) cancellation is
            # re-delivered at every await, so asyncio.shield alone would not protect it.
            with anyio.CancelScope(shield=True):
                await _save(sessionmaker, record)
        except Exception:
            # Never let a failed save replace the real outcome (the model's error, or a
            # finished answer). Log what matters for the budget, never the question.
            logger.exception(
                "Could not record an LLM request (model=%s, status=%s, cost_usd=%s)",
                model,
                status.value,
                record.cost_usd,
            )


def _record(
    *,
    public_id: uuid.UUID,
    origin: RequestOrigin,
    conversation_id: int | None,
    question: str,
    model: str,
    status: RequestStatus,
    error: str | None,
    done: AnswerDone | None,
    max_cost_usd: Decimal | None,
    answer: str,
    retrieved: list[dict[str, Any]],
    duration_ms: int,
    time_to_first_token_ms: int | None,
) -> LLMRequestRecord:
    # Token counts exist only for a finished answer
    usage = done.usage if done is not None else Usage(input_tokens=0, output_tokens=0)
    return LLMRequestRecord(
        public_id=public_id,
        origin=origin.value,
        conversation_id=conversation_id,
        # Masked here, the one place every row passes through: contact data a visitor typed
        # (or the model repeated) never reaches the database. The joined answer is masked, so
        # an e-mail split across two streamed chunks is still found.
        question=mask_personal_data(question),
        model=model,
        status=status.value,
        stop_reason=done.stop_reason if done is not None else None,
        error=error,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        cache_write_5m_input_tokens=usage.cache_write_5m_input_tokens,
        cache_write_1h_input_tokens=usage.cache_write_1h_input_tokens,
        cost_usd=_cost(done, max_cost_usd),
        time_to_first_token_ms=time_to_first_token_ms,
        duration_ms=duration_ms,
        answer=mask_personal_data(answer),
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


async def record_llm_call(
    sessionmaker: async_sessionmaker[AsyncSession],
    *,
    origin: RequestOrigin,
    model: str,
    prompt: str,
    output: str,
    status: RequestStatus,
    usage: Usage,
    cost_usd: Decimal,
    duration_ms: int,
    stop_reason: str | None = None,
    error: str | None = None,
) -> None:
    """Save one finished call that isn't a visitor's answer (e.g. the eval judge's).

    Same table and same masking as answers, so one log holds every call and its cost.
    """
    usage_fields = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_input_tokens": usage.cache_read_input_tokens,
        "cache_write_5m_input_tokens": usage.cache_write_5m_input_tokens,
        "cache_write_1h_input_tokens": usage.cache_write_1h_input_tokens,
    }
    await _save(
        sessionmaker,
        LLMRequestRecord(
            public_id=uuid.uuid4(),
            origin=origin.value,
            question=mask_personal_data(prompt),
            model=model,
            status=status.value,
            stop_reason=stop_reason,
            error=error,
            **usage_fields,
            cost_usd=cost_usd,
            time_to_first_token_ms=None,
            duration_ms=duration_ms,
            answer=mask_personal_data(output),
            retrieved=[],
            sources=[],
        ),
    )


async def _save(sessionmaker: async_sessionmaker[AsyncSession], record: LLMRequestRecord) -> None:
    # Its own session and transaction: the log survives whatever the caller does with theirs
    async with sessionmaker() as session, session.begin():
        session.add(record)


def _cost(done: AnswerDone | None, max_cost_usd: Decimal | None) -> Decimal:
    """The real cost of a finished call; otherwise the ceiling if the model was reached, else 0.

    Fail closed: a call that failed or was abandoned after reaching the model was billed for
    what it read and wrote so far, but reported no usage. Logging it at 0 would let a client
    that drops every connection early bypass the daily budget.
    """
    if done is not None:
        return done.cost_usd
    if max_cost_usd is None:
        return Decimal(0)
    # The column keeps 8 decimals: round up so storage never understates the ceiling
    return max_cost_usd.quantize(_EIGHT_DECIMALS, rounding=ROUND_CEILING)


_EIGHT_DECIMALS = Decimal("0.00000001")


def _error_name(exc: BaseException) -> str:
    """The class name only (messages can contain internals), plus the cause's class name."""
    name = type(exc).__name__
    if exc.__cause__ is not None:
        name += f"({type(exc.__cause__).__name__})"
    return name


def _ms(seconds: float) -> int:
    return round(seconds * 1000)
