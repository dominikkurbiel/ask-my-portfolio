"""add chunking fingerprint to documents

Revision ID: 789a8b20a8a3
Revises: c3d5f42d279d
Create Date: 2026-11-30 14:34:25.369513
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "789a8b20a8a3"
down_revision: str | Sequence[str] | None = "c3d5f42d279d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Existing rows need a value for the NOT NULL column. "unknown" matches no real fingerprint,
    # so documents indexed before this migration are simply re-chunked once on the next run.
    op.add_column(
        "documents",
        sa.Column("chunking", sa.String(length=100), nullable=False, server_default="unknown"),
    )
    # The default was only for existing rows; new rows always get the real fingerprint
    op.alter_column("documents", "chunking", server_default=None)


def downgrade() -> None:
    op.drop_column("documents", "chunking")
