"""Ingestion: turning content (markdown, later code from GitHub) into indexed chunks."""

from app.modules.ingestion.chunking import Chunk, chunk_markdown
from app.modules.ingestion.models import EMBEDDING_DIMENSIONS, ChunkRecord, DocumentRecord

__all__ = ["EMBEDDING_DIMENSIONS", "Chunk", "ChunkRecord", "DocumentRecord", "chunk_markdown"]
