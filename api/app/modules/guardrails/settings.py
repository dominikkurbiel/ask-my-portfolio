"""Settings that change at runtime (later from the admin panel), stored in the database.

The table is key-value: one row per setting, so new settings need no schema change. What a
setting is (its key, type, default and rule) is declared once, in the SETTINGS registry below.
The database stores only values; reading them back checks each one against its definition, and
a missing, unknown or invalid value falls back to the default.
"""

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from sqlalchemy import DateTime, String, func, select
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.modules.llm import DEFAULT_MODEL, MODELS

logger = logging.getLogger(__name__)

# The most an admin can set as the daily budget: a typo like 1000 for 10.00 must not go through
MAX_DAILY_BUDGET_USD = Decimal("20")
# An amount an admin sets: whole dollars, optionally with cents (the web form's rule too)
_AMOUNT = re.compile(r"\d+(\.\d{1,2})?")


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
        # 0 is allowed: it pauses the chat's spending. The cap also applies to stored values
        check=lambda budget: 0 <= budget <= MAX_DAILY_BUDGET_USD,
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


class InvalidSettingsError(ValueError):
    """An update was rejected; `errors` says what is wrong with each key."""

    def __init__(self, errors: dict[str, str]) -> None:
        super().__init__("; ".join(f"{key}: {message}" for key, message in errors.items()))
        self.errors = errors


def prepare_update(changes: Mapping[str, object]) -> dict[str, object]:
    """The JSON values to store for an admin's partial update, checked against the registry.

    All or nothing: every problem is collected and the whole update is rejected if there is one,
    so a half-applied change (a new model without its new budget) can't happen.
    """
    prepared: dict[str, object] = {}
    errors: dict[str, str] = {}
    for key, value in changes.items():
        setting = _BY_KEY.get(key)
        if setting is None:
            errors[key] = "is not a setting"
            continue
        try:
            prepared[key] = _encode(setting, _decode(setting, _as_stored(setting, value)))
        except InvalidSettingError as error:
            errors[key] = str(error)
    if errors:
        raise InvalidSettingsError(errors)
    return prepared


def _as_stored(setting: Setting, value: object) -> object:
    """An update's value in the form the database holds, so one decoder checks both.

    Amounts must be dollars and cents as people write them ("2.50", "3"): Decimal also reads
    "1e1" or "0.001", which would be stored as "1E+1" and shown back that way.
    """
    if setting.kind is not Decimal:
        return value
    amount = str(value) if isinstance(value, Decimal) else value
    if isinstance(amount, str) and _AMOUNT.fullmatch(amount) is None:
        raise InvalidSettingError("must be dollars and cents, such as '2.50'")
    return amount


def _encode(setting: Setting, value: object) -> object:
    # Money as a string: a JSON number would be a float and lose exactness
    return str(value) if setting.kind is Decimal else value


async def save_settings(session: AsyncSession, prepared: Mapping[str, object]) -> None:
    """Store values from `prepare_update`, one row per key (insert or overwrite). The caller
    commits."""
    if not prepared:
        return
    statement = insert(AppSettingsRecord).values(
        [{"key": key, "value": value} for key, value in prepared.items()]
    )
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=[AppSettingsRecord.key],
            set_={"value": statement.excluded.value, "updated_at": func.now()},
        )
    )
