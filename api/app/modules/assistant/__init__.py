"""Assistant: answering a visitor, composed from guardrails, answering and telemetry."""

from app.modules.assistant.service import AssistantDependencies, ask

__all__ = ["AssistantDependencies", "ask"]
