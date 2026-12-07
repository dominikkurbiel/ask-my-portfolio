"""What one call to the model cost, computed from the token counts the API reports."""

from dataclasses import dataclass, fields
from decimal import Decimal

from app.modules.llm.registry import get_model

_PER_MILLION = Decimal(1_000_000)
# The Message Batches API halves the price of every kind of token
BATCH_DISCOUNT = Decimal("0.5")


@dataclass(frozen=True)
class Usage:
    """Token counts of one call, as the API's `usage` field reports them."""

    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_write_5m_input_tokens: int = 0
    cache_write_1h_input_tokens: int = 0

    def __post_init__(self) -> None:
        for field in fields(self):
            if getattr(self, field.name) < 0:
                raise ValueError(f"{field.name} cannot be negative")

    @property
    def prompt_tokens(self) -> int:
        """Everything the model read: what decides the long-prompt price tier."""
        return (
            self.input_tokens
            + self.cache_read_input_tokens
            + self.cache_write_5m_input_tokens
            + self.cache_write_1h_input_tokens
        )


def cost_usd(model_id: str, usage: Usage, *, batch: bool = False) -> Decimal:
    """Exact cost in USD: each kind of token times its price per million (halved in a batch)."""
    model = get_model(model_id)
    prices = model.prices
    if (
        model.long_prompt_prices is not None
        and model.long_prompt_threshold is not None
        and usage.prompt_tokens > model.long_prompt_threshold
    ):
        prices = model.long_prompt_prices

    total = (
        usage.input_tokens * prices.input
        + usage.output_tokens * prices.output
        + usage.cache_read_input_tokens * prices.cache_read
        + usage.cache_write_5m_input_tokens * prices.cache_write_5m
        + usage.cache_write_1h_input_tokens * prices.cache_write_1h
    )
    cost = total / _PER_MILLION
    return cost * BATCH_DISCOUNT if batch else cost
