"""Ask the assistant from the terminal: `uv run poe ask "Did she build a billing service?"`.

Calls the real model (it costs a fraction of a cent) through ask(), so the guardrails and the
llm_requests log apply exactly as they will for the web chat.
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable
from contextlib import aclosing

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import get_settings
from app.db import create_engine
from app.modules.answering import (
    AnswerCitation,
    AnswerDone,
    AnswerStarted,
    AnswerText,
    load_owner_rules,
)
from app.modules.assistant.service import AssistantDependencies, ask
from app.modules.embeddings import create_embedder
from app.modules.guardrails import GuardrailError
from app.modules.llm import LLMConfigurationError, create_llm_provider


async def run(question: str, deps: AssistantDependencies, write: Callable[[str], None]) -> int:
    """Stream the answer through `write`; return the process exit code."""
    try:
        async with aclosing(ask(question, deps)) as events:
            async for event in events:
                match event:
                    case AnswerText():
                        write(event.text)
                    case AnswerDone():
                        write(_summary(event))
                    case AnswerStarted() | AnswerCitation():
                        pass
    except GuardrailError as error:
        write(f"Not answered ({error.code}).\n")
        return 1
    return 0


def _summary(done: AnswerDone) -> str:
    lines = ["", "", "Sources:"]
    lines += [
        f"  [{number}] {' > '.join((source.document_path, *source.heading_path))}"
        for number, source in enumerate(done.sources, start=1)
    ] or ["  (none cited)"]
    usage = done.usage
    lines.append(
        f"{done.model} · {usage.input_tokens} in"
        f" (+{usage.cache_read_input_tokens} cache read) · {usage.output_tokens} out"
        f" · ${done.cost_usd:.6f} · stop: {done.stop_reason}"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the portfolio assistant a question")
    parser.add_argument("question")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    owner_name = settings.owner_name
    if not owner_name:
        raise SystemExit("OWNER_NAME is not set: add it to the .env file")
    try:
        llm = create_llm_provider(settings)
    except LLMConfigurationError as error:
        raise SystemExit(str(error)) from error
    # Built before the event loop starts: no blocking file I/O inside async code
    owner_rules = load_owner_rules(settings.content_dir)
    embedder = create_embedder(settings)

    async def run_once() -> int:
        engine = create_engine(settings.database_url)
        try:
            deps = AssistantDependencies(
                sessionmaker=async_sessionmaker(engine, expire_on_commit=False),
                embedder=embedder,
                llm=llm,
                owner_name=owner_name,
                owner_rules=owner_rules,
            )
            return await run(args.question, deps, _print)
        finally:
            await engine.dispose()

    sys.exit(asyncio.run(run_once()))


def _print(text: str) -> None:
    print(text, end="", flush=True)


if __name__ == "__main__":
    main()
