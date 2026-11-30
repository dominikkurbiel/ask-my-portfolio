"""Ingestion: turning content (markdown, later code from GitHub) into indexed chunks."""

from app.modules.ingestion.chunking import Chunk, chunk_markdown
from app.modules.ingestion.indexing import IndexReport, index_documents
from app.modules.ingestion.models import EMBEDDING_DIMENSIONS, ChunkRecord, DocumentRecord
from app.modules.ingestion.sources import SourceFile, load_markdown_files

__all__ = [
    "EMBEDDING_DIMENSIONS",
    "Chunk",
    "ChunkRecord",
    "DocumentRecord",
    "IndexReport",
    "SourceFile",
    "chunk_markdown",
    "index_documents",
    "load_markdown_files",
]
