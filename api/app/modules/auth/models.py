"""The table owned by the auth module: signed-in admin sessions."""

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class AdminSessionRecord(Base):
    """One sign-in. The browser holds the random token in a cookie; only its hash is stored here.

    Signing out deletes the row, so a session can be ended at any time (a signed JWT couldn't).
    """

    __tablename__ = "admin_sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    # SHA-256 hex of the cookie token; unique and indexed: every admin request looks it up
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    github_user_id: Mapped[int] = mapped_column(BigInteger)
    # Shown in the panel; GitHub logins are at most 39 characters
    github_login: Mapped[str] = mapped_column(String(39))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
