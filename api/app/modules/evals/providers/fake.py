"""A fake judge for tests: returns scripted outcomes, no network and no cost."""

from collections.abc import Callable, Sequence

from app.modules.evals.judge import JudgeVerdict
from app.modules.evals.port import Judged, JudgeOutcome, JudgeRequest
from app.modules.llm import Usage

FAKE_JUDGE_MODEL = "fake-judge"


class FakeJudge:
    def __init__(self, decide: Callable[[JudgeRequest], JudgeVerdict | JudgeOutcome]) -> None:
        """`decide` returns a verdict (wrapped as Judged) or a whole outcome (e.g. a failure)."""
        self._decide = decide
        self.requests: list[JudgeRequest] = []

    async def judge_all(self, requests: Sequence[JudgeRequest]) -> list[JudgeOutcome]:
        self.requests.extend(requests)
        outcomes: list[JudgeOutcome] = []
        for request in requests:
            decided = self._decide(request)
            if isinstance(decided, JudgeVerdict):
                decided = Judged(
                    key=request.key,
                    verdict=decided,
                    model=FAKE_JUDGE_MODEL,
                    usage=Usage(input_tokens=0, output_tokens=0),
                    batch=False,
                )
            outcomes.append(decided)
        return outcomes
