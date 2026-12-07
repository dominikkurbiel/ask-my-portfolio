"""POST /api/chat: the visitor's question in, the answer out as a stream of Server-Sent Events."""

import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.http import require_json
from app.modules.assistant import AssistantDependencies, ask
from app.modules.chat.sse import MAX_BODY_QUESTION_CHARS, format_sse, to_sse
from app.modules.conversations import continue_or_start

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    question: Annotated[str, Field(max_length=MAX_BODY_QUESTION_CHARS)]
    # The id from this chat's "conversation" event; omitted for the first question
    conversation_id: uuid.UUID | None = None


@router.post(
    "/chat",
    name="chat",
    summary="Ask the assistant (answer streamed as Server-Sent Events)",
    response_class=StreamingResponse,
    dependencies=[Depends(require_json)],
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
    deps: AssistantDependencies | None = request.app.state.assistant
    return StreamingResponse(
        _stream(body.question, body.conversation_id, deps),
        media_type="text/event-stream",
        # no-cache: proxies must not store the stream. no-transform: they must not change it
        # either; compression (e.g. the Next.js proxy's gzip) buffers the events and the whole
        # answer arrives at once. X-Accel-Buffering: nginx-style proxies flush each event.
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


async def _stream(
    question: str, conversation_id: uuid.UUID | None, deps: AssistantDependencies | None
) -> AsyncGenerator[str]:
    if deps is None:
        # No API key or owner name configured: the app runs, the assistant doesn't
        yield format_sse("error", {"code": "assistant_unavailable"})
        return
    async with deps.sessionmaker() as session, session.begin():
        conversation = await continue_or_start(session, conversation_id)
    # First, so the browser keeps the id even if the answer then fails or is rejected
    yield format_sse("conversation", {"conversation_id": str(conversation.public_id)})
    # aclosing: when the visitor disconnects, the server cancels this stream and everything
    # upstream (telemetry, the model call) is closed at once
    # One id for the stream, its llm_requests row and any feedback on the answer
    request_id = uuid.uuid4()
    answer = ask(question, deps, request_id=request_id, conversation_id=conversation.id)
    async with aclosing(to_sse(answer, request_id=request_id)) as events:
        async for event in events:
            yield event
