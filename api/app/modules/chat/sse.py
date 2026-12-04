"""Answer events → Server-Sent Events, the format the browser reads as the answer streams.

Only what the interface needs leaves the server: text, citations (section path and quoted text)
and the list of sources. Costs, token counts, chunk ids and retrieval scores stay internal.
"""

import json
import logging
import uuid
from collections.abc import AsyncGenerator, AsyncIterable
from typing import assert_never

from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerEvent,
    AnswerStarted,
    AnswerText,
    Source,
)
from app.modules.guardrails import GuardrailError
from app.modules.llm import LLMError

logger = logging.getLogger(__name__)

# A cap on the question in the request body, checked when the body is validated (before the
# assistant runs, but after the server has read the body: the size of the body itself is capped
# by the reverse proxy). The guardrail's limit on the stripped question is lower (500).
MAX_BODY_QUESTION_CHARS = 2000


def format_sse(event: str, data: dict[str, object]) -> str:
    """One SSE event. JSON escapes newlines, so `data` is always a single line."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


async def to_sse(
    events: AsyncIterable[AnswerEvent], *, request_id: uuid.UUID | None = None
) -> AsyncGenerator[str]:
    """The answer as SSE events; a failure becomes one final "error" event with a code only.

    `request_id` goes out with "done", so the browser can refer to the answer (feedback).
    """
    try:
        async for event in events:
            match event:
                case AnswerStarted():
                    pass  # what was retrieved stays on the server
                case AnswerText():
                    yield format_sse("text", {"text": event.text})
                case AnswerCitation():
                    yield format_sse(
                        "citation",
                        {"source": _source(event.source), "cited_text": event.cited_text},
                    )
                case AnswerDone():
                    done: dict[str, object] = {
                        "sources": [_source(source) for source in event.sources],
                        "stop_reason": event.stop_reason,
                    }
                    if request_id is not None:
                        done["request_id"] = str(request_id)
                    yield format_sse("done", done)
                case _:
                    assert_never(event)
    except GuardrailError as error:
        yield format_sse("error", {"code": error.code})
    except LLMError:
        yield format_sse("error", {"code": "model_unavailable"})
    except Exception:
        # The details go to the logs, never to the visitor
        logger.exception("Unexpected error while streaming an answer")
        yield format_sse("error", {"code": "internal_error"})


def _source(source: Source) -> dict[str, object]:
    return {"document_path": source.document_path, "heading_path": list(source.heading_path)}
