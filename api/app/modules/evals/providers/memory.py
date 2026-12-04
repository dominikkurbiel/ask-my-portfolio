"""A verdict store in memory: for tests, and for runs that shouldn't keep anything."""

from app.modules.evals.judge import JudgeVerdict


class InMemoryVerdictStore:
    def __init__(self) -> None:
        self._verdicts: dict[str, JudgeVerdict] = {}

    async def get(self, key: str) -> JudgeVerdict | None:
        return self._verdicts.get(key)

    async def put(self, key: str, verdict: JudgeVerdict) -> None:
        self._verdicts[key] = verdict
