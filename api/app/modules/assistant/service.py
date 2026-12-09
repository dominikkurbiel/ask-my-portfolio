"""ask(): the one entry point for answering a visitor's question.

Every interface (the CLI now, the HTTP endpoint later) calls this, never answer() directly, so no
path can reach the paid model without the guardrails or without being recorded.
"""

import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.modules.answering import AnswerEvent, prepare_answer, stream_answer
from app.modules.embeddings import Embedder
from app.modules.guardrails import (
    MAX_QUESTION_CHARS,
    GuardrailError,
    RuntimeSettings,
    check_budget,
    check_question,
    load_runtime_settings,
)
from app.modules.llm import Effort, LLMProvider
from app.modules.privacy import mask_personal_data
from app.modules.telemetry import RequestOrigin, record_llm_request

# An e-mail is at most 254 characters: masking this much past the limit catches contact data
# that crosses the cut, while a huge question is never scanned in full
_MASK_MARGIN = 300


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class AssistantDependencies:
    """Everything ask() needs, built once by the composition root (or a test)."""

    sessionmaker: async_sessionmaker[AsyncSession]
    embedder: Embedder
    llm: LLMProvider
    owner_name: str
    owner_rules: str = ""
    load_settings: Callable[[AsyncSession], Awaitable[RuntimeSettings]] = load_runtime_settings
    now: Callable[[], datetime] = _utc_now


async def ask(
    question: str,
    deps: AssistantDependencies,
    *,
    request_id: uuid.UUID | None = None,
    origin: RequestOrigin = RequestOrigin.CHAT,
    effort: Effort | None = None,
    conversation_id: int | None = None,
) -> AsyncGenerator[AnswerEvent]:
    """Answer `question` with every guardrail applied and the call recorded.

    Order: settings → kill switch and length (cheap, before retrieval) → retrieval → budget
    (needs the built request) → model. Whatever happens, one llm_requests row is written,
    including rejections, so the admin panel can count them. `request_id` becomes that row's
    public id (see record_llm_request); `origin` says who asked (a visitor or an eval run, which
    skips the visitors' daily budget);
    `effort` overrides the model's own effort (evals compare them; the chat never sets it);
    `conversation_id` groups the question with the rest of the visitor's chat.
    """
    # Strip once, here: everything after sees the same question, and padding can't slip a
    # huge input past the length check
    question = question.strip()

    # Short sessions only: each one borrows a pooled connection for a few milliseconds of
    # reads and gives it back. None is open while the model writes (seconds), otherwise a
    # handful of concurrent visitors would exhaust the connection pool.
    async with deps.sessionmaker() as session:
        settings = await deps.load_settings(session)

    async def guarded() -> AsyncGenerator[AnswerEvent]:
        check_question(question, settings)
        async with deps.sessionmaker() as session:
            prepared = await prepare_answer(
                question,
                session=session,
                embedder=deps.embedder,
                owner_name=deps.owner_name,
                owner_rules=deps.owner_rules,
                model=settings.model,
                effort=effort,
            )
            # The daily budget protects the public chat; an eval run has its own cost cap
            if origin == RequestOrigin.CHAT:
                await check_budget(session, prepared.request, settings, now=deps.now())
        # The session is closed here; from now on only the model is involved
        async with aclosing(stream_answer(prepared, deps.llm)) as events:
            async for event in events:
                yield event

    recorded = record_llm_request(
        guarded(),
        # A rejected, too-long question is stored cut to the limit, never in full. Masked
        # before the cut: an e-mail cut in half would no longer be recognised.
        question=mask_personal_data(question[: MAX_QUESTION_CHARS + _MASK_MARGIN])[
            :MAX_QUESTION_CHARS
        ],
        model=settings.model,
        sessionmaker=deps.sessionmaker,
        rejected=(GuardrailError,),
        request_id=request_id,
        origin=origin,
        conversation_id=conversation_id,
    )
    # aclosing: if our consumer stops early, everything upstream is closed now (the recorder
    # writes its row, the model stream and its HTTP response are closed), not by the GC later
    async with aclosing(recorded) as events:
        async for event in events:
            yield event
