"""LLM: the models the app can call, how it talks to them, and what each call costs."""

from app.modules.llm.costs import BATCH_DISCOUNT, Usage, cost_usd
from app.modules.llm.estimate import estimate_max_cost_usd
from app.modules.llm.factory import LLMConfigurationError, create_llm_provider
from app.modules.llm.port import (
    CitationDelta,
    Completed,
    IncompleteStreamError,
    LLMError,
    LLMEvent,
    LLMProvider,
    LLMRequest,
    SourceDocument,
    TextDelta,
)
from app.modules.llm.providers.anthropic import usage_from_anthropic
from app.modules.llm.providers.fake import FakeLLMProvider
from app.modules.llm.registry import DEFAULT_MODEL, MODELS, Effort, ModelInfo, Prices, get_model

__all__ = [
    "BATCH_DISCOUNT",
    "DEFAULT_MODEL",
    "MODELS",
    "CitationDelta",
    "Completed",
    "Effort",
    "FakeLLMProvider",
    "IncompleteStreamError",
    "LLMConfigurationError",
    "LLMError",
    "LLMEvent",
    "LLMProvider",
    "LLMRequest",
    "ModelInfo",
    "Prices",
    "SourceDocument",
    "TextDelta",
    "Usage",
    "cost_usd",
    "create_llm_provider",
    "estimate_max_cost_usd",
    "get_model",
    "usage_from_anthropic",
]
