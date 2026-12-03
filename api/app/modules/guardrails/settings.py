"""Settings that change at runtime (later from the admin panel), stored in the database.

The table is key-value: one row per setting, so new settings need no schema change. What a
setting is (its key, type, default and rule) is declared once, in the SETTINGS registry below.
The database stores only values; reading them back checks each one against its definition, and
a missing, unknown or invalid value falls back to the default.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from sqlalchemy import DateTime, String, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.modules.llm import DEFAULT_MODEL, MODELS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuntimeSettings:
    model: str
    daily_budget_usd: Decimal
    enabled: bool  # the kill switch: False stops every call to the model


@dataclass(frozen=True)
class Setting:
    """The definition of one runtime setting."""

    key: str  # the row key, and the RuntimeSettings field it fills
    kind: type  # str, bool or Decimal (stored as a string to stay exact)
    default: Any
    description: str
    check: Callable[[Any], bool] | None = None  # an extra rule on top of the type
    # The value to use when the stored one is invalid; None means the default. Safety switches
    # fail closed: an invalid "enabled" turns the assistant off rather than leaving it on.
    on_invalid: Any = None


SETTINGS: tuple[Setting, ...] = (
    Setting(
        key="model",
        kind=str,
        default=DEFAULT_MODEL,
        description="Model that answers visitors",
        check=lambda model: model in MODELS,
    ),
    Setting(
        key="daily_budget_usd",
        kind=Decimal,
        default=Decimal("1.00"),
        description="Spending limit per day (UTC), in USD",
        check=lambda budget: budget >= 0,
    ),
    Setting(
        key="enabled",
        kind=bool,
        default=True,
        description="Kill switch: off stops every call to the model",
        on_invalid=False,
    ),
)

DEFAULT_RUNTIME_SETTINGS = RuntimeSettings(**{s.key: s.default for s in SETTINGS})


class AppSettingsRecord(Base):
    """One row per setting, e.g. ("daily_budget_usd", "1.00") or ("enabled", false)."""

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[Any] = mapped_column(JSONB)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class InvalidSettingError(ValueError):
    pass


def _decode(setting: Setting, value: object) -> Any:
    """A JSON value as the setting's type, or InvalidSettingError."""
    decoded: object
    if setting.kind is Decimal:
        # Money arrives as a string: a JSON number would be a float and lose exactness
        if not isinstance(value, str):
            raise InvalidSettingError("must be a decimal string such as '1.00'")
        try:
            decoded = Decimal(value)
        except InvalidOperation as error:
            raise InvalidSettingError("must be a decimal string such as '1.00'") from error
        if not decoded.is_finite():
            raise InvalidSettingError("must be a finite amount")
    elif isinstance(value, setting.kind):
        decoded = value
    else:
        raise InvalidSettingError(f"must be of type {setting.kind.__name__}")
    if setting.check is not None and not setting.check(decoded):
        raise InvalidSettingError("is not an allowed value")
    return decoded


_BY_KEY = {setting.key: setting for setting in SETTINGS}


async def load_runtime_settings(session: AsyncSession) -> RuntimeSettings:
    """The stored settings on top of the defaults; bad or unknown rows are skipped and logged."""
    records = await session.scalars(select(AppSettingsRecord))
    overrides: dict[str, Any] = {}
    for record in records:
        setting = _BY_KEY.get(record.key)
        if setting is None:
            logger.warning("Ignoring unknown setting %r", record.key)
            continue
        try:
            overrides[record.key] = _decode(setting, record.value)
        except InvalidSettingError as error:
            logger.warning("Ignoring invalid setting %r: %s", record.key, error)
            if setting.on_invalid is not None:
                overrides[record.key] = setting.on_invalid
    return replace(DEFAULT_RUNTIME_SETTINGS, **overrides)
