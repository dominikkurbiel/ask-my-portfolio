"""Building the real LLM provider from settings (no network: nothing is called)."""

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.modules.llm import LLMConfigurationError, create_llm_provider
from app.modules.llm.providers.anthropic import AnthropicProvider


def settings(api_key: str | None) -> Settings:
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        anthropic_api_key=None if api_key is None else SecretStr(api_key),
        anthropic_timeout_seconds=12.5,
        anthropic_max_retries=0,
    )


def test_missing_api_key_is_a_clear_configuration_error() -> None:
    with pytest.raises(LLMConfigurationError, match="ANTHROPIC_API_KEY"):
        create_llm_provider(settings(None))


def test_blank_api_key_is_a_configuration_error() -> None:
    with pytest.raises(LLMConfigurationError):
        create_llm_provider(settings("   "))


def test_provider_uses_the_configured_timeout_and_retries() -> None:
    provider = create_llm_provider(settings("test-key-not-real"))

    assert isinstance(provider, AnthropicProvider)
    assert provider.client.timeout == 12.5
    assert provider.client.max_retries == 0


def test_the_api_key_is_never_shown_in_the_settings() -> None:
    assert "test-key-not-real" not in repr(settings("test-key-not-real"))
