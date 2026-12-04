"""Registry of the LLM models the app can use, with their provider and prices.

Prices are USD per million tokens, as published by each provider (checked December 2026).
APIs report token counts, not money, so the cost of every call is computed from these.
Adding a model of another provider is a new entry here plus an adapter for its API.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

# How much the model may reason before answering (the API's output_config.effort)
type Effort = Literal["low", "medium", "high", "max"]


@dataclass(frozen=True)
class Prices:
    """USD per million tokens, for each kind of token."""

    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write_5m: Decimal
    cache_write_1h: Decimal


@dataclass(frozen=True)
class ModelInfo:
    id: str
    label: str
    # Which adapter calls the model, e.g. "anthropic"
    provider: str
    prices: Prices
    # Some models cost more for long prompts: above the threshold, the whole request
    # (output included) is priced at long_prompt_prices
    long_prompt_prices: Prices | None = None
    long_prompt_threshold: int | None = None
    # How the model should reason for a short answer from a few documents. Measured: with the
    # default adaptive thinking, Haiku spent ~850 of 1024 output tokens thinking and the answer
    # was cut off. Models that accept it turn thinking off; the others ask for low effort.
    thinking: Mapping[str, str] | None = None  # sent as the `thinking` parameter
    effort: Effort | None = None  # output_config.effort, unless a request overrides it


def _prices(
    input: str, output: str, cache_read: str, cache_write_5m: str, cache_write_1h: str
) -> Prices:
    # Strings, not floats: Decimal("0.1") is exactly 0.1, Decimal(0.1) is not
    return Prices(
        input=Decimal(input),
        output=Decimal(output),
        cache_read=Decimal(cache_read),
        cache_write_5m=Decimal(cache_write_5m),
        cache_write_1h=Decimal(cache_write_1h),
    )


HAIKU = ModelInfo(
    id="claude-haiku-5-5",
    label="Claude Haiku 5.5",
    provider="anthropic",
    prices=_prices("0.10", "0.50", "0.01", "0.125", "0.20"),
    long_prompt_prices=_prices("0.50", "2.50", "0.05", "0.625", "1.00"),
    long_prompt_threshold=100_000,
    thinking={"type": "disabled"},
    # Measured: with thinking "disabled" alone Haiku 5.5 still sent a thinking block (~600 of
    # 780 output tokens). Effort is the lever that actually lowers it; at "low" the same
    # question used 214 tokens and no thinking block.
    effort="low",
)

# The middle option: about 20x Haiku's price per answer, for when evals show Haiku falls short
SONNET = ModelInfo(
    id="claude-sonnet-5-5",
    label="Claude Sonnet 5.5",
    provider="anthropic",
    prices=_prices("2.00", "10.00", "0.10", "2.50", "4.00"),
    effort="low",  # Sonnet 5.5 rejects disabled thinking
)

# The strongest model: the judge for answer evals rather than the default for visitors
OPUS = ModelInfo(
    id="claude-opus-5-5",
    label="Claude Opus 5.5",
    provider="anthropic",
    prices=_prices("4.00", "20.00", "0.20", "5.00", "8.00"),
    effort="low",  # Opus 5.5 always thinks; effort is its only control
)

MODELS: dict[str, ModelInfo] = {model.id: model for model in (HAIKU, SONNET, OPUS)}

# Fast and cheap: a short answer from a few CV chunks costs a fraction of a cent
DEFAULT_MODEL = HAIKU.id


def get_model(model_id: str) -> ModelInfo:
    try:
        return MODELS[model_id]
    except KeyError:
        raise ValueError(f"Unknown model: {model_id!r}") from None
