"""RecordingJudge: every judge outcome becomes one llm_requests row with origin eval_judge."""

from collections.abc import AsyncIterator
from decimal import Decimal

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import create_engine
from app.modules.evals import JudgePrompt, JudgeVerdict
from app.modules.evals.port import Judged, JudgeFailed, JudgeOutcome, JudgeRequest
from app.modules.evals.providers.fake import FakeJudge
from app.modules.evals.recording import RecordingJudge
from app.modules.llm import Usage, cost_usd
from app.modules.telemetry import LLMRequestRecord, RequestOrigin
from tests.integration.tags import unique_tag

pytestmark = pytest.mark.integration

MODEL = "claude-sonnet-5-5"
USAGE = Usage(input_tokens=1200, output_tokens=300)
VERDICT = JudgeVerdict(
    reasoning="Names the billing service.",
    facts=(),
    unsupported_claims=(),
    must_not_violations=(),
    refused=True,
    language_matches=True,
)


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def tag(sessionmaker: async_sessionmaker[AsyncSession]) -> AsyncIterator[str]:
    """Marks this test's prompts; their rows are deleted afterwards."""
    value = unique_tag()
    try:
        yield value
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.question.contains(value))
            )


def request(key: str, tag: str) -> JudgeRequest:
    return JudgeRequest(key=key, prompt=JudgePrompt(system="Grade.", user=f"<answer>{key} {tag}"))


async def rows(tag: str, sessionmaker: async_sessionmaker[AsyncSession]) -> list[LLMRequestRecord]:
    async with sessionmaker() as session:
        found = await session.scalars(
            select(LLMRequestRecord)
            .where(LLMRequestRecord.question.contains(tag))
            .order_by(LLMRequestRecord.question)
        )
        return list(found)


async def test_every_outcome_is_logged_as_an_eval_judge_call(
    tag: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    def decide(r: JudgeRequest) -> JudgeOutcome:
        if r.key == "a_r0":
            return Judged(key=r.key, verdict=VERDICT, model=MODEL, usage=USAGE, batch=True)
        return JudgeFailed(key=r.key, reason="refusal", model=MODEL, usage=USAGE, batch=True)

    times = iter([10.0, 12.5])
    judge = RecordingJudge(
        FakeJudge(decide), model=MODEL, sessionmaker=sessionmaker, clock=lambda: next(times)
    )

    outcomes = await judge.judge_all([request("a_r0", tag), request("b_r0", tag)])

    assert [o.key for o in outcomes] == ["a_r0", "b_r0"]
    judged, refused = await rows(tag, sessionmaker)
    assert {judged.origin, refused.origin} == {RequestOrigin.EVAL_JUDGE}
    assert (judged.status, judged.answer) == ("ok", VERDICT.model_dump_json())
    assert (refused.status, refused.stop_reason, refused.answer) == ("refused", "refusal", "")
    # Batch price: half of the list price
    assert judged.cost_usd == cost_usd(MODEL, USAGE, batch=True)
    assert judged.cost_usd == cost_usd(MODEL, USAGE) * Decimal("0.5")
    assert (judged.duration_ms, judged.input_tokens, judged.output_tokens) == (2500, 1200, 300)


async def test_a_failure_without_a_reply_is_logged_as_an_error_at_no_cost(
    tag: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    failure = JudgeFailed(key="a_r0", reason="api_error", detail="RateLimitError")
    judge = RecordingJudge(FakeJudge(lambda _: failure), model=MODEL, sessionmaker=sessionmaker)

    await judge.judge_all([request("a_r0", tag)])

    (row,) = await rows(tag, sessionmaker)
    assert (row.status, row.error, row.model) == ("error", "api_error: RateLimitError", MODEL)
    assert row.cost_usd == Decimal(0)
    assert row.stop_reason is None
