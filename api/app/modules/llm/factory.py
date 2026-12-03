"""Building the real provider from settings (the composition root calls this)."""

from anthropic import AsyncAnthropic

from app.config import Settings
from app.modules.llm.port import LLMProvider
from app.modules.llm.providers.anthropic import AnthropicProvider


class LLMConfigurationError(ValueError):
    """The provider can't be built: settings are missing."""


def create_llm_provider(settings: Settings) -> LLMProvider:
    key = settings.anthropic_api_key
    if key is None or not key.get_secret_value().strip():
        raise LLMConfigurationError(
            "ANTHROPIC_API_KEY is not set: add it to the .env file (never to the code)"
        )
    client = AsyncAnthropic(
        api_key=key.get_secret_value(),
        timeout=settings.anthropic_timeout_seconds,
        max_retries=settings.anthropic_max_retries,
    )
    return AnthropicProvider(client)
