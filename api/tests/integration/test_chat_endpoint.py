"""POST /api/chat: the answer streamed as Server-Sent Events, on a real database."""

import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import create_engine
from app.main import create_app
from app.modules.chat import MAX_BODY_QUESTION_CHARS
from app.modules.conversations import ConversationRecord
from app.modules.embeddings import FakeEmbedder
from app.modules.guardrails import RuntimeSettings
from app.modules.ingestion import (
    EMBEDDING_DIMENSIONS,
    ChunkRecord,
    DocumentRecord,
    SourceFile,
    index_documents,
)
from app.modules.llm import (
    DEFAULT_MODEL,
    CitationDelta,
    Completed,
    FakeLLMProvider,
    LLMError,
    LLMEvent,
    LLMProvider,
    TextDelta,
    Usage,
)
from app.modules.telemetry import LLMRequestRecord, RequestStatus
from tests.integration.tags import unique_tag

pytestmark = pytest.mark.integration

OWNER = "Jane Doe"
INTERNALS = "sk-secret https://internal"

CV = (
    "# Jane Doe\n\n"
    "Software engineer from Łódź.\n\n"
    "## Experience\n\n"
    "Built a billing service handling payments and retries.\n\n"
    "## Skills\n\n"
    "Python, PostgreSQL, TypeScript.\n"
)

USAGE = Usage(input_tokens=1200, output_tokens=80)
FINISHED: tuple[LLMEvent, ...] = (
    TextDelta("Tak, zbudowała "),
    TextDelta("usługę płatności."),
    Completed(usage=USAGE, stop_reason="end_turn"),
)

type LoadSettings = Callable[[AsyncSession], Awaitable[RuntimeSettings]]
type SseEvent = tuple[str, dict[str, object]]


def loader(*, budget: str = "100.00", enabled: bool = True) -> LoadSettings:
    """A `load_settings` returning fixed settings instead of reading app_settings rows."""

    async def load(session: AsyncSession) -> RuntimeSettings:
        return RuntimeSettings(
            model=DEFAULT_MODEL, daily_budget_usd=Decimal(budget), enabled=enabled
        )

    return load


def settings(database_url: str, *, owner_name: str | None = OWNER) -> Settings:
    # Passed explicitly: values given here win over a developer's .env. No API key: the tests
    # inject a fake model, and the real one must never be built from a local key.
    return Settings(
        environment="test",
        database_url=database_url,
        owner_name=owner_name,
        anthropic_api_key=None,
    )


@asynccontextmanager
async def client_for(
    app_settings: Settings,
    *,
    llm: LLMProvider | None = None,
    load_settings: LoadSettings | None = None,
) -> AsyncGenerator[AsyncClient]:
    app = create_app(
        app_settings,
        embedder=FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
        llm=llm,
        load_settings=load_settings or loader(),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


def parse_sse(body: str) -> list[SseEvent]:
    """The (event name, data) pairs of a text/event-stream body."""
    events: list[SseEvent] = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        name: str | None = None
        data: str | None = None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = line.removeprefix("data: ")
        assert name is not None, block
        assert data is not None, block
        events.append((name, json.loads(data)))
    return events


def after_conversation(events: Sequence[SseEvent]) -> list[SseEvent]:
    """The events after the first one, which always names the visitor's conversation."""
    name, data = events[0]
    assert name == "conversation"
    assert isinstance(data["conversation_id"], str)
    return list(events[1:])


def texts_of(events: Sequence[SseEvent]) -> list[object]:
    return [data["text"] for name, data in events if name == "text"]


@pytest.fixture
async def sessionmaker(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(database_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def source(sessionmaker: async_sessionmaker[AsyncSession]) -> AsyncIterator[str]:
    """A small CV committed under a source unique to the test, deleted afterwards."""
    name = f"chat-endpoint-test-{uuid.uuid4()}"
    async with sessionmaker() as session, session.begin():
        await index_documents(
            session,
            FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS),
            source=name,
            files=[SourceFile(path="cv.md", text=CV)],
        )
    try:
        yield name
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(delete(DocumentRecord).where(DocumentRecord.source == name))


@pytest.fixture
async def marker(sessionmaker: async_sessionmaker[AsyncSession], source: str) -> AsyncIterator[str]:
    """A token unique to the test: put it in every question; its rows are deleted afterwards."""
    token = f"[{unique_tag()}]"
    try:
        yield token
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(LLMRequestRecord).where(LLMRequestRecord.question.contains(token))
            )


def question_with(marker: str) -> str:
    return f"Czy zbudowała usługę płatności? {marker}"


async def rows_for(
    marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> list[LLMRequestRecord]:
    async with sessionmaker() as session:
        rows = await session.scalars(
            select(LLMRequestRecord)
            .where(LLMRequestRecord.question.contains(marker))
            .order_by(LLMRequestRecord.id)
        )
        return list(rows)


async def chunk_id_of(
    sessionmaker: async_sessionmaker[AsyncSession], source: str, heading: str
) -> int:
    """The id of the committed chunk whose heading path ends with `heading`."""
    async with sessionmaker() as session:
        chunks = await session.scalars(
            select(ChunkRecord).join(DocumentRecord).where(DocumentRecord.source == source)
        )
        (chunk_id,) = [chunk.id for chunk in chunks if chunk.heading_path[-1] == heading]
        return chunk_id


# The happy path


async def test_streams_the_answer_as_server_sent_events(database_url: str, marker: str) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "no-cache" in response.headers["cache-control"]


async def test_intermediaries_may_not_compress_or_buffer_the_stream(
    database_url: str, marker: str
) -> None:
    # Measured: the Next.js dev proxy gzipped the stream, so the whole answer arrived at once.
    # no-transform tells every proxy (Next.js, a CDN) to pass the bytes through untouched.
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    directives = {part.strip() for part in response.headers["cache-control"].split(",")}
    assert directives == {"no-cache", "no-transform"}
    assert response.headers["x-accel-buffering"] == "no"


async def test_text_events_arrive_in_order_and_the_stream_ends_with_done(
    database_url: str, marker: str
) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    events = parse_sse(response.text)
    assert texts_of(events) == ["Tak, zbudowała ", "usługę płatności."]
    name, done = events[-1]
    assert name == "done"
    assert done["sources"] == []
    assert done["stop_reason"] == "end_turn"
    assert [name for name, _ in events] == ["conversation", "text", "text", "done"]


async def test_a_finished_answer_records_exactly_one_ok_row(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        await client.post("/api/chat", json={"question": question_with(marker)})

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.OK
    assert row.answer == "Tak, zbudowała usługę płatności."


async def test_the_body_never_contains_cost_usage_or_chunk_ids(
    database_url: str, marker: str
) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    for key in ("cost_usd", "usage", "input_tokens", "chunk_id", "retrieved", "score"):
        assert f'"{key}"' not in response.text


async def test_a_citation_is_streamed_and_listed_in_done(
    database_url: str,
    marker: str,
    source: str,
    sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    chunk_id = await chunk_id_of(sessionmaker, source, "Experience")
    llm = FakeLLMProvider(
        [
            TextDelta("She built a billing service."),
            CitationDelta(source=f"chunk:{chunk_id}", cited_text="billing service"),
            Completed(usage=USAGE, stop_reason="end_turn"),
        ]
    )

    async with client_for(settings(database_url), llm=llm) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    cited = {"document_path": "cv.md", "heading_path": ["Jane Doe", "Experience"]}
    events = parse_sse(response.text)
    assert ("citation", {"source": cited, "cited_text": "billing service"}) in events
    name, done = events[-1]
    assert name == "done"
    assert done["sources"] == [cited]


# The request id: how the browser refers to an answer (feedback)


async def test_done_carries_the_public_id_of_the_recorded_row(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    name, done = parse_sse(response.text)[-1]
    (row,) = await rows_for(marker, sessionmaker)
    assert name == "done"
    assert done["request_id"] == str(row.public_id)


async def test_every_answer_gets_its_own_request_id(database_url: str, marker: str) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        first = await client.post("/api/chat", json={"question": question_with(marker)})
        second = await client.post("/api/chat", json={"question": question_with(marker)})

    ids = {parse_sse(response.text)[-1][1]["request_id"] for response in (first, second)}
    assert len(ids) == 2


async def test_the_request_id_is_random_not_the_row_number(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # Sequential ids would let a visitor rate other visitors' answers by counting
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    request_id = parse_sse(response.text)[-1][1]["request_id"]
    (row,) = await rows_for(marker, sessionmaker)
    assert uuid.UUID(str(request_id)).version == 4
    assert request_id != str(row.id)


# Invalid requests: rejected before any streaming


@pytest.mark.parametrize(
    "headers",
    [{}, {"content-type": "text/plain"}, {"content-type": "application/x-www-form-urlencoded"}],
)
async def test_a_body_not_sent_as_json_is_rejected_before_the_model(
    database_url: str,
    marker: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    headers: dict[str, str],
) -> None:
    # Another website can send these without a CORS preflight (a "simple request")
    llm = FakeLLMProvider(FINISHED)
    body = json.dumps({"question": question_with(marker)}).encode()

    async with client_for(settings(database_url), llm=llm) as client:
        response = await client.post("/api/chat", content=body, headers=headers)

    assert response.status_code == 415
    assert llm.requests == []
    assert await rows_for(marker, sessionmaker) == []


async def test_json_with_a_charset_is_accepted(database_url: str, marker: str) -> None:
    body = json.dumps({"question": question_with(marker)}).encode()

    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post(
            "/api/chat", content=body, headers={"content-type": "application/json; charset=utf-8"}
        )

    assert response.status_code == 200


async def test_a_question_over_the_body_limit_is_rejected_with_422(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)
    question = marker + "x" * MAX_BODY_QUESTION_CHARS

    async with client_for(settings(database_url), llm=llm) as client:
        response = await client.post("/api/chat", json={"question": question})

    assert response.status_code == 422
    assert not response.headers["content-type"].startswith("text/event-stream")
    assert llm.requests == []
    assert await rows_for(marker, sessionmaker) == []


async def test_a_question_at_the_body_limit_is_accepted(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    # Over the guardrail limit, so it streams a guardrail error rather than a 422
    question = marker + "x" * (MAX_BODY_QUESTION_CHARS - len(marker))

    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={"question": question})

    assert response.status_code == 200
    assert parse_sse(response.text) == [("error", {"code": "question_too_long"})]


async def test_a_body_without_a_question_is_rejected_with_422(database_url: str) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.post("/api/chat", json={})

    assert response.status_code == 422


# Errors while answering: a 200 stream ending with an "error" event


async def test_a_guardrail_rejection_streams_only_an_error_event(
    database_url: str, marker: str
) -> None:
    llm = FakeLLMProvider(FINISHED)

    async with client_for(
        settings(database_url), llm=llm, load_settings=loader(budget="0")
    ) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    assert response.status_code == 200
    assert after_conversation(parse_sse(response.text)) == [("error", {"code": "budget_exceeded"})]
    assert llm.requests == []


async def test_a_guardrail_rejection_records_one_rejected_row(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(
        settings(database_url), llm=FakeLLMProvider(FINISHED), load_settings=loader(budget="0")
    ) as client:
        await client.post("/api/chat", json={"question": question_with(marker)})

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.REJECTED


async def test_a_disabled_assistant_streams_assistant_disabled(
    database_url: str, marker: str
) -> None:
    async with client_for(
        settings(database_url), llm=FakeLLMProvider(FINISHED), load_settings=loader(enabled=False)
    ) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    # Stopped before the conversation: a switched-off assistant starts none
    assert parse_sse(response.text) == [("error", {"code": "assistant_disabled"})]


async def test_a_model_failure_mid_answer_streams_the_text_then_model_unavailable(
    database_url: str, marker: str
) -> None:
    llm = FakeLLMProvider([TextDelta("Tak, "), TextDelta("zbudowała")], error=LLMError(INTERNALS))

    async with client_for(settings(database_url), llm=llm) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    assert response.status_code == 200
    assert after_conversation(parse_sse(response.text)) == [
        ("text", {"text": "Tak, "}),
        ("text", {"text": "zbudowała"}),
        ("error", {"code": "model_unavailable"}),
    ]


async def test_a_model_failure_never_leaks_the_error_message(
    database_url: str, marker: str
) -> None:
    llm = FakeLLMProvider([TextDelta("Tak, ")], error=LLMError(INTERNALS))

    async with client_for(settings(database_url), llm=llm) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    assert "sk-secret" not in response.text
    assert "https://internal" not in response.text


async def test_a_model_failure_records_one_error_row(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider([TextDelta("Tak, ")], error=LLMError(INTERNALS))

    async with client_for(settings(database_url), llm=llm) as client:
        await client.post("/api/chat", json={"question": question_with(marker)})

    (row,) = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.ERROR


# Not configured: the app starts, the endpoint says the assistant is unavailable


async def test_without_an_llm_the_app_starts_and_streams_assistant_unavailable(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    async with client_for(settings(database_url)) as client:
        health = await client.get("/api/health")
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    assert health.status_code == 200
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.text) == [("error", {"code": "assistant_unavailable"})]
    assert await rows_for(marker, sessionmaker) == []


async def test_without_an_owner_name_the_endpoint_streams_assistant_unavailable(
    database_url: str, marker: str, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    llm = FakeLLMProvider(FINISHED)

    async with client_for(settings(database_url, owner_name=None), llm=llm) as client:
        response = await client.post("/api/chat", json={"question": question_with(marker)})

    assert response.status_code == 200
    assert parse_sse(response.text) == [("error", {"code": "assistant_unavailable"})]
    assert llm.requests == []
    assert await rows_for(marker, sessionmaker) == []


# The contract


async def test_the_route_is_in_the_openapi_schema_as_chat(database_url: str) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        response = await client.get("/api/openapi.json")

    operation = response.json()["paths"]["/api/chat"]["post"]
    assert operation["operationId"] == "chat"


# Conversations: the questions of one chat are grouped for the admin panel


@pytest.fixture
async def conversations(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[list[str]]:
    """Public ids of the conversations a test's chat created; deleted afterwards."""
    created: list[str] = []
    try:
        yield created
    finally:
        async with sessionmaker() as session, session.begin():
            await session.execute(
                delete(ConversationRecord).where(
                    ConversationRecord.public_id.in_([uuid.UUID(c) for c in created])
                )
            )


async def ask_in_chat(
    client: AsyncClient,
    question: str,
    conversations: list[str],
    conversation_id: str | None = None,
) -> tuple[str, list[SseEvent]]:
    """Ask once; return the conversation id the server sent first, and the other events."""
    body: dict[str, object] = {"question": question}
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    response = await client.post("/api/chat", json=body)
    events = parse_sse(response.text)
    returned = events[0][1]["conversation_id"]
    assert isinstance(returned, str)
    conversations.append(returned)
    return returned, after_conversation(events)


async def conversation_of(
    sessionmaker: async_sessionmaker[AsyncSession], row: LLMRequestRecord
) -> ConversationRecord:
    async with sessionmaker() as session:
        record = await session.get(ConversationRecord, row.conversation_id)
    assert record is not None
    return record


async def test_the_first_question_starts_a_conversation(
    database_url: str,
    marker: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    conversations: list[str],
) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        conversation_id, events = await ask_in_chat(client, question_with(marker), conversations)

    assert events[-1][0] == "done"
    [row] = await rows_for(marker, sessionmaker)
    conversation = await conversation_of(sessionmaker, row)
    assert str(conversation.public_id) == conversation_id


async def test_questions_sent_with_the_id_stay_in_one_conversation(
    database_url: str,
    marker: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    conversations: list[str],
) -> None:
    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        first, _ = await ask_in_chat(client, question_with(marker), conversations)
        second, _ = await ask_in_chat(client, question_with(marker), conversations, first)

    assert second == first
    rows = await rows_for(marker, sessionmaker)
    assert len(rows) == 2
    assert rows[0].conversation_id == rows[1].conversation_id
    conversation = await conversation_of(sessionmaker, rows[1])
    assert conversation.last_message_at >= conversation.created_at


async def test_an_unknown_conversation_id_starts_a_new_conversation(
    database_url: str,
    marker: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    conversations: list[str],
) -> None:
    made_up = str(uuid.uuid4())

    async with client_for(settings(database_url), llm=FakeLLMProvider(FINISHED)) as client:
        returned, _ = await ask_in_chat(client, question_with(marker), conversations, made_up)

    # The server hands out ids: the made-up one is never stored
    assert returned != made_up
    [row] = await rows_for(marker, sessionmaker)
    assert str((await conversation_of(sessionmaker, row)).public_id) == returned


async def test_a_rejected_question_still_belongs_to_the_conversation(
    database_url: str,
    marker: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    conversations: list[str],
) -> None:
    llm = FakeLLMProvider(FINISHED)
    too_long = question_with(marker) + " x" * 300

    async with client_for(settings(database_url), llm=llm) as client:
        conversation_id, _ = await ask_in_chat(client, question_with(marker), conversations)
        returned, events = await ask_in_chat(client, too_long, conversations, conversation_id)

    assert returned == conversation_id
    assert events == [("error", {"code": "question_too_long"})]
    _, row = await rows_for(marker, sessionmaker)
    assert row.status == RequestStatus.REJECTED
    assert str((await conversation_of(sessionmaker, row)).public_id) == conversation_id


@pytest.mark.parametrize(
    ("question", "load_settings", "code"),
    [
        ("x" * 600, loader(), "question_too_long"),
        ("   ", loader(), "empty_question"),
        ("Did she build it?", loader(enabled=False), "assistant_disabled"),
    ],
    ids=["too-long", "empty", "switched-off"],
)
async def test_a_question_stopped_by_the_cheap_checks_starts_no_conversation(
    database_url: str,
    sessionmaker: async_sessionmaker[AsyncSession],
    question: str,
    load_settings: LoadSettings,
    code: str,
) -> None:
    async with sessionmaker() as session:
        before = await session.scalar(select(func.count()).select_from(ConversationRecord))

    async with client_for(
        settings(database_url), llm=FakeLLMProvider(FINISHED), load_settings=load_settings
    ) as client:
        response = await client.post("/api/chat", json={"question": question})

    # A bot posting in a loop must not fill the conversations table
    assert parse_sse(response.text) == [("error", {"code": code})]
    async with sessionmaker() as session:
        after = await session.scalar(select(func.count()).select_from(ConversationRecord))
    assert after == before


async def test_a_database_failure_before_the_answer_streams_internal_error(
    database_url: str,
) -> None:
    async def broken(session: AsyncSession) -> RuntimeSettings:
        raise RuntimeError("connection lost")

    async with client_for(
        settings(database_url), llm=FakeLLMProvider(FINISHED), load_settings=broken
    ) as client:
        response = await client.post("/api/chat", json={"question": "Did she build it?"})

    assert response.status_code == 200
    assert parse_sse(response.text) == [("error", {"code": "internal_error"})]
    assert "connection lost" not in response.text


async def test_a_malformed_conversation_id_is_refused(database_url: str) -> None:
    llm = FakeLLMProvider(FINISHED)

    async with client_for(settings(database_url), llm=llm) as client:
        response = await client.post(
            "/api/chat", json={"question": "Hi?", "conversation_id": "not-a-uuid"}
        )

    assert response.status_code == 422
    assert llm.requests == []
