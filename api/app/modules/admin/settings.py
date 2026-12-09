"""The runtime settings as the admin panel reads and changes them.

The rules (types, allowed values, the budget cap) live in the guardrails' SETTINGS registry;
this module only shapes them for the panel and adds the list of models to choose from.
"""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.guardrails import MAX_DAILY_BUDGET_USD, load_runtime_settings
from app.modules.llm import MODELS


class ModelOption(BaseModel):
    """A model the chat can use, with its prices so the admin sees what a switch costs."""

    id: str
    label: str
    input_usd_per_mtok: Decimal
    output_usd_per_mtok: Decimal


class AdminSettings(BaseModel):
    model: str
    daily_budget_usd: Decimal
    # The kill switch: false stops every call to the model
    enabled: bool
    max_daily_budget_usd: Decimal
    models: list[ModelOption]


class SettingsUpdate(BaseModel):
    """Only the settings being changed; a field left out keeps its value.

    The budget is a decimal string ("2.50"), not a JSON number: money must stay exact. Strict
    types: "true" is not a bool. Unknown fields are rejected rather than silently ignored.
    """

    model_config = ConfigDict(extra="forbid")

    model: StrictStr | None = None
    daily_budget_usd: StrictStr | None = None
    enabled: StrictBool | None = None


class SettingsRejected(BaseModel):
    """Why an update was rejected, per setting; nothing was changed."""

    errors: dict[str, str]


async def read_settings(session: AsyncSession) -> AdminSettings:
    settings = await load_runtime_settings(session)
    return AdminSettings(
        model=settings.model,
        daily_budget_usd=settings.daily_budget_usd,
        enabled=settings.enabled,
        max_daily_budget_usd=MAX_DAILY_BUDGET_USD,
        models=[
            ModelOption(
                id=model.id,
                label=model.label,
                input_usd_per_mtok=model.prices.input,
                output_usd_per_mtok=model.prices.output,
            )
            for model in MODELS.values()
        ],
    )
