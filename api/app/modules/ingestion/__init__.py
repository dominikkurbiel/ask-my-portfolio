"""Ingestion: turning content (markdown, later code from GitHub) into indexed chunks."""

from app.modules.ingestion.chunking import Chunk, chunk_markdown

__all__ = ["Chunk", "chunk_markdown"]
