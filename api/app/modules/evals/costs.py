"""What an eval run may cost: a pessimistic ceiling checked before anything is paid, and a
running tally that stops the run if reality outgrows the ceiling.

The ceiling catches a misconfigured run (Opus answers, five reps) before its first request;
the tally is the second line of defence. The Anthropic console's spend limit stays the hard one.
"""

from decimal import Decimal

from app.modules.answering import DEFAULT_MAX_TOKENS
from app.modules.evals.config import EvalConfig
from app.modules.evals.judge import JUDGE_MAX_TOKENS
from app.modules.llm import Usage, cost_usd

# Upper bounds on prompt size, to be checked against the real usage logged by the pilot run.
# An answer: the rules plus the retrieved chunks and the question.
ANSWER_INPUT_TOKENS_CEILING = 8000
# A verdict: the judge's rules plus the same chunks, the expected facts and the answer.
JUDGE_INPUT_TOKENS_CEILING = 10000

__all__ = [
    "ANSWER_INPUT_TOKENS_CEILING",
    "JUDGE_INPUT_TOKENS_CEILING",
    "JUDGE_MAX_TOKENS",
    "CostCapError",
    "RunBudget",
    "answer_ceiling_usd",
    "check_affordable",
    "judge_ceiling_usd",
    "run_ceiling_usd",
]


class CostCapError(ValueError):
    """Even the ceiling of the run is over its cost cap: the run doesn't start."""

    def __init__(self, estimate_usd: Decimal, cap_usd: Decimal) -> None:
        self.estimate_usd = estimate_usd
        self.cap_usd = cap_usd
        super().__init__(
            f"the run could cost up to ${estimate_usd:.2f}, over its cap of ${cap_usd}:"
            " raise max_cost_usd, or run fewer cases or reps"
        )


def answer_ceiling_usd(model: str) -> Decimal:
    """One answer at its worst: every prompt token at the cache write price (the dearest kind
    of input) and the full max_tokens of output."""
    ceiling = Usage(
        input_tokens=0,
        output_tokens=DEFAULT_MAX_TOKENS,
        cache_write_5m_input_tokens=ANSWER_INPUT_TOKENS_CEILING,
    )
    return cost_usd(model, ceiling)


def judge_ceiling_usd(model: str, *, batch: bool) -> Decimal:
    """One verdict at its worst: the judge prompt isn't cached, and the full max_tokens."""
    ceiling = Usage(input_tokens=JUDGE_INPUT_TOKENS_CEILING, output_tokens=JUDGE_MAX_TOKENS)
    return cost_usd(model, ceiling, batch=batch)


def run_ceiling_usd(config: EvalConfig, case_count: int) -> Decimal:
    """The whole run at its worst: one answer and one verdict per case and rep."""
    per_case = answer_ceiling_usd(config.answer_model) + judge_ceiling_usd(
        config.judge_model, batch=config.use_batch
    )
    return case_count * config.reps * per_case


def check_affordable(config: EvalConfig, case_count: int) -> Decimal:
    """The run's ceiling, or CostCapError if it is over the cap."""
    estimate = run_ceiling_usd(config, case_count)
    if estimate > config.max_cost_usd:
        raise CostCapError(estimate, config.max_cost_usd)
    return estimate


class RunBudget:
    """The money actually spent during one run, against its cap."""

    def __init__(self, cap_usd: Decimal) -> None:
        self.cap_usd = cap_usd
        self.spent_usd = Decimal(0)

    @property
    def remaining_usd(self) -> Decimal:
        # Negative after an overshoot: the money was spent, the tally must show it
        return self.cap_usd - self.spent_usd

    def can_afford(self, amount_usd: Decimal) -> bool:
        return self.spent_usd + amount_usd <= self.cap_usd

    def add(self, cost_usd: Decimal) -> None:
        """Count a cost already paid; never refused, even over the cap."""
        if cost_usd < 0:
            raise ValueError(f"a cost can't be negative: {cost_usd}")
        self.spent_usd += cost_usd
