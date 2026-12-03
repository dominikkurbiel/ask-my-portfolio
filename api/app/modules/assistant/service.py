"""ask(): the one entry point for answering a visitor's question.

Every interface (the CLI now, the HTTP endpoint later) calls this, never answer() directly, so no
path can reach the paid model without the guardrails or without being recorded.
"""

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.modules.answering import AnswerEvent, answer
from app.modules.embeddings import Embedder
from app.modules.guardrails import (
    MAX_QUESTION_CHARS,
    RuntimeSettings,
    check_budget,
    check_question,
    load_runtime_settings,
)
from app.modules.llm import LLMProvider, LLMRequest
from app.modules.telemetry import record_llm_request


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


async def ask(question: str, deps: AssistantDependencies) -> AsyncGenerator[AnswerEvent]:
    """Answer `question` with every guardrail applied and the call recorded.

    Order: settings → kill switch and length (cheap, before retrieval) → retrieval → budget
    (needs the built request) → model. Whatever happens, one llm_requests row is written,
    including rejections, so the admin panel can count them.
    """
    # Strip once, here: everything after sees the same question, and padding can't slip a
    # huge input past the length check
    question = question.strip()

    async with deps.sessionmaker() as session:
        settings = await deps.load_settings(session)

        async def check_budget_before_call(request: LLMRequest) -> None:
            await check_budget(session, request, settings, now=deps.now())

        async def guarded() -> AsyncGenerator[AnswerEvent]:
            check_question(question, settings)
            async for event in answer(
                question,
                session=session,
                embedder=deps.embedder,
                llm=deps.llm,
                owner_name=deps.owner_name,
                owner_rules=deps.owner_rules,
                model=settings.model,
                before_model_call=check_budget_before_call,
            ):
                yield event

        recorded = record_llm_request(
            guarded(),
            # A rejected, too-long question is stored cut to the limit, never in full
            question=question[:MAX_QUESTION_CHARS],
            model=settings.model,
            sessionmaker=deps.sessionmaker,
        )
        # aclosing: if our consumer stops early, close the recorder now, so its row is written
        # at once instead of whenever garbage collection gets to the abandoned generator.
        # (Stopping the upstream model call on disconnect is wired with the endpoint, stage 4.)
        async with aclosing(recorded) as events:
            async for event in events:
                yield event
