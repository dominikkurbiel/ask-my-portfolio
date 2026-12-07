"""A verdict store in a JSONL file: one `{"key": ..., "verdict": {...}}` object per line.

Append-only, so a verdict is on disk as soon as it is paid for, and a run stopped halfway keeps
what it bought. The last line of a key wins. A line that can't be read (corrupt, or a verdict
of an older schema) is skipped with a warning: a cache miss, never a crash.

The file holds what the judge wrote about the answers, so for the private dataset it describes
the real CV: keep it out of git.
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from app.modules.evals.judge import JudgeVerdict

logger = logging.getLogger(__name__)


class JsonlVerdictStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._verdicts: dict[str, JudgeVerdict] | None = None  # read on first use

    async def get(self, key: str) -> JudgeVerdict | None:
        return (await self._loaded()).get(key)

    async def put(self, key: str, verdict: JudgeVerdict) -> None:
        verdicts = await self._loaded()
        line = json.dumps(
            {"key": key, "verdict": verdict.model_dump(mode="json")}, ensure_ascii=False
        )
        # File I/O in a worker thread: it must not block the event loop
        await asyncio.to_thread(self._append, line)
        verdicts[key] = verdict

    async def _loaded(self) -> dict[str, JudgeVerdict]:
        if self._verdicts is None:
            self._verdicts = await asyncio.to_thread(self._read)
        return self._verdicts

    def _read(self) -> dict[str, JudgeVerdict]:
        if not self._path.is_file():
            return {}
        verdicts: dict[str, JudgeVerdict] = {}
        with self._path.open(encoding="utf-8") as file:
            for number, text in enumerate(file, start=1):
                if not text.strip():
                    continue
                entry = _parse(text)
                if entry is None:
                    logger.warning("Skipping unreadable line %d of %s", number, self._path)
                    continue
                key, verdict = entry
                verdicts[key] = verdict
        return verdicts

    def _append(self, line: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")


def _parse(text: str) -> tuple[str, JudgeVerdict] | None:
    try:
        data: object = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    entry = cast(dict[str, object], data)
    key = entry.get("key")
    if not isinstance(key, str) or "verdict" not in entry:
        return None
    try:
        return key, JudgeVerdict.model_validate(entry["verdict"])
    except ValidationError:
        return None
