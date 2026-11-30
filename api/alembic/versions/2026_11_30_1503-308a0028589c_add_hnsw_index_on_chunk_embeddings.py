"""add hnsw index on chunk embeddings

Revision ID: 308a0028589c
Revises: 789a8b20a8a3
Create Date: 2026-11-30 15:03:56.727780
"""

from collections.abc import Sequence

from alembic import op

revision: str = "308a0028589c"
down_revision: str | Sequence[str] | None = "789a8b20a8a3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # HNSW: approximate nearest-neighbour search for the <=> (cosine distance) operator
    op.create_index(
        "ix_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_embedding_hnsw", table_name="chunks")
