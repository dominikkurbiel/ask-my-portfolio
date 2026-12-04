"""Tables owned by the ingestion module: indexed documents and their chunks."""

from datetime import datetime

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

# Size of the vectors stored in chunks.embedding. It must match the embedding model
# (paraphrase-multilingual-mpnet-base-v2 has 768); switching to a model with another size
# needs a migration and a full re-index.
EMBEDDING_DIMENSIONS = 768


class DocumentRecord(Base):
    """One source file (e.g. content/cv.md). Its text lives in its chunks."""

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("source", "path"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    # Where the document comes from: "content" now, GitHub repositories in stage 6
    source: Mapped[str] = mapped_column(String(100))
    # Path inside the source, e.g. "cv.md"
    path: Mapped[str] = mapped_column(Text)
    # sha256 of the file: an unchanged file is skipped when re-indexing
    content_hash: Mapped[str] = mapped_column(String(64))
    # How the file was chunked (chunker version + max_chars): a change forces re-chunking
    chunking: Mapped[str] = mapped_column(String(100))
    indexed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list["ChunkRecord"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ChunkRecord.position",
    )


class ChunkRecord(Base):
    """A fragment of a document with its embedding: one row per chunk."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "position"),
        # Approximate nearest-neighbour index for cosine distance (the <=> operator).
        # m / ef_construction are pgvector's defaults, written out so they are visible.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    # Order of the chunk inside its document (0, 1, 2, ...)
    position: Mapped[int]
    heading_path: Mapped[list[str]] = mapped_column(ARRAY(Text))
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(VECTOR(EMBEDDING_DIMENSIONS))
    # Which model produced the embedding, so vectors from different models are never mixed
    embedding_model: Mapped[str] = mapped_column(String(200))
    # sha256 of the embedded text: unchanged chunks reuse their stored embedding
    content_hash: Mapped[str] = mapped_column(String(64))
    # Marked with <!-- pin --> in the content: always sent to the model with the search results
    pinned: Mapped[bool] = mapped_column(default=False, server_default=false())

    document: Mapped[DocumentRecord] = relationship(back_populates="chunks")
