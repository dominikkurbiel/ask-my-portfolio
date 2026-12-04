"""Ingestion: turning content (markdown, later code from GitHub) into indexed chunks."""

from app.modules.ingestion.chunking import Chunk, chunk_markdown, chunking_fingerprint
from app.modules.ingestion.indexing import IndexReport, index_documents
from app.modules.ingestion.models import EMBEDDING_DIMENSIONS, ChunkRecord, DocumentRecord
from app.modules.ingestion.sources import CONTENT_SOURCE, SourceFile, load_markdown_files

__all__ = [
    "CONTENT_SOURCE",
    "EMBEDDING_DIMENSIONS",
    "Chunk",
    "ChunkRecord",
    "DocumentRecord",
    "IndexReport",
    "SourceFile",
    "chunk_markdown",
    "chunking_fingerprint",
    "index_documents",
    "load_markdown_files",
]
