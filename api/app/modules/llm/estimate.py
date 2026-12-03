"""A cost ceiling for a request, known before it is sent (the real cost is only known after)."""

import math
from decimal import Decimal

from app.modules.llm.costs import Usage, cost_usd
from app.modules.llm.port import LLMRequest


def estimate_max_cost_usd(request: LLMRequest) -> Decimal:
    """A pessimistic ceiling for the cost of `request`.

    About one token per two characters (real text averages more characters per token), every
    prompt token at the cache write price (dearer than plain input) and the full max_tokens of
    output. Used to stop requests before the budget runs out, and as the cost logged for a call
    that reached the model but never reported its usage (failed or abandoned midway).
    """
    chars = (
        len(request.system)
        + sum(len(document.title) + len(document.text) for document in request.documents)
        + len(request.question)
    )
    ceiling = Usage(
        input_tokens=0,
        output_tokens=request.max_tokens,
        cache_write_5m_input_tokens=math.ceil(chars / 2),
    )
    return cost_usd(request.model, ceiling)
