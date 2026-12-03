"""LLM: the models the app can call, how it talks to them, and what each call costs."""

from app.modules.llm.costs import Usage, cost_usd
from app.modules.llm.estimate import estimate_max_cost_usd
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
from app.modules.llm.providers.fake import FakeLLMProvider
from app.modules.llm.registry import DEFAULT_MODEL, MODELS, ModelInfo, Prices, get_model

__all__ = [
    "DEFAULT_MODEL",
    "MODELS",
    "CitationDelta",
    "Completed",
    "FakeLLMProvider",
    "IncompleteStreamError",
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
    "estimate_max_cost_usd",
    "get_model",
]
