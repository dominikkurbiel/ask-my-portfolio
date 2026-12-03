"""The `poe ask` command's output, on a real database with a fake model (no API cost)."""

from collections.abc import AsyncIterator
from decimal import Decimal

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import create_engine
from app.modules.assistant import AssistantDependencies
from app.modules.assistant.cli import run
from app.modules.embeddings import FakeEmbedder
from app.modules.guardrails import RuntimeSettings
from app.modules.ingestion import EMBEDDING_DIMENSIONS, DocumentRecord, SourceFile, index_documents
from app.modules.llm import (
    DEFAULT_MODEL,
    Completed,
    FakeLLMProvider,
    LLMProvider,
    TextDelta,
    Usage,
)
from app.modules.telemetry import LLMRequestRecord
from tests.integration.tags import unique_tag

pytestmark = pytest.mark.integration

CV = "# Jane Doe\n\n## Billing service\n\nA FastAPI service that generates invoices.\n"


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def marker(sessionmaker: async_sessionmaker[AsyncSession]) -> AsyncIterator[str]:
    """Indexes a tiny CV under a unique source; removes it and the logged rows afterwards."""
    marker = f"cli-test-{unique_tag()}"
    async with sessionmaker() as session, session.begin():
        await index_documents(
            session,
            FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
            source=marker,
            files=[SourceFile(path="cv.md", text=CV)],
        )
    try:
        yield marker
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(delete(DocumentRecord).where(DocumentRecord.source == marker))
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.question.contains(marker))
            )


def dependencies(
    sessionmaker: async_sessionmaker[AsyncSession], llm: LLMProvider, budget: str = "1.00"
) -> AssistantDependencies:
    async def load_settings(_: AsyncSession) -> RuntimeSettings:
        return RuntimeSettings(model=DEFAULT_MODEL, daily_budget_usd=Decimal(budget), enabled=True)

    return AssistantDependencies(
        sessionmaker=sessionmaker,
        embedder=FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
        llm=llm,
        owner_name="Jane Doe",
        load_settings=load_settings,
    )


async def test_prints_the_answer_and_a_summary(
    sessionmaker: async_sessionmaker[AsyncSession], marker: str
) -> None:
    llm = FakeLLMProvider(
        [
            TextDelta("Yes, she built "),
            TextDelta("a billing service."),
            Completed(Usage(input_tokens=2400, output_tokens=300), stop_reason="end_turn"),
        ]
    )
    output: list[str] = []

    exit_code = await run(f"invoices {marker}", dependencies(sessionmaker, llm), output.append)

    printed = "".join(output)
    assert exit_code == 0
    assert "Yes, she built a billing service." in printed
    assert DEFAULT_MODEL in printed
    assert "2400" in printed
    assert "$0.00039" in printed  # 2400 * 0.10 + 300 * 0.50 per million


async def test_a_blocked_question_prints_why_and_fails(
    sessionmaker: async_sessionmaker[AsyncSession], marker: str
) -> None:
    llm = FakeLLMProvider()
    output: list[str] = []

    exit_code = await run(
        f"invoices {marker}", dependencies(sessionmaker, llm, budget="0"), output.append
    )

    assert exit_code == 1
    assert "budget_exceeded" in "".join(output)
    assert llm.requests == []
