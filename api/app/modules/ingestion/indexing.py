"""Incremental indexing: files → chunks → embeddings → documents and chunks tables.

Work is skipped wherever possible, because embedding is the expensive part:
- a file whose hash didn't change (and was embedded by the same model) is not touched;
- in a changed file, chunks whose text didn't change reuse their stored embedding.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.modules.embeddings import Embedder, Vector
from app.modules.ingestion.chunking import chunk_markdown, chunking_fingerprint
from app.modules.ingestion.models import EMBEDDING_DIMENSIONS, ChunkRecord, DocumentRecord
from app.modules.ingestion.sources import SourceFile


@dataclass(frozen=True)
class IndexReport:
    """What one indexing run did."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0


async def index_documents(
    session: AsyncSession,
    embedder: Embedder,
    *,
    source: str,
    files: Sequence[SourceFile],
    max_chars: int = 1500,
) -> IndexReport:
    """Make the stored documents of `source` match `files`.

    Only flushes: the caller owns the transaction and decides when to commit.
    """
    _validate(embedder, files)

    stored = await session.scalars(
        select(DocumentRecord)
        .where(DocumentRecord.source == source)
        .options(selectinload(DocumentRecord.chunks))
    )
    remaining = {document.path: document for document in stored}

    chunking = chunking_fingerprint(max_chars)
    added = updated = unchanged = embedded = reused = 0
    for file in files:
        file_hash = _sha256(file.text)
        document = remaining.pop(file.path, None)

        if document is not None and _is_up_to_date(
            document, file_hash, chunking, embedder.model_name
        ):
            unchanged += 1
            continue

        # Embeddings we can keep: same chunk text, same model
        reusable: dict[str, Vector] = {}
        if document is not None:
            reusable = {
                chunk.content_hash: list(chunk.embedding)
                for chunk in document.chunks
                if chunk.embedding_model == embedder.model_name
            }

        chunks = chunk_markdown(file.text, max_chars=max_chars)
        hashes = [_sha256(chunk.text) for chunk in chunks]
        # One batch per document: the model is much faster on many texts at once
        to_embed = [
            chunk.text for chunk, h in zip(chunks, hashes, strict=True) if h not in reusable
        ]
        vectors = await embedder.embed_documents(to_embed) if to_embed else []
        _check_vectors(vectors, expected_count=len(to_embed))
        new_vectors = iter(vectors)

        records: list[ChunkRecord] = []
        for position, (chunk, text_hash) in enumerate(zip(chunks, hashes, strict=True)):
            if text_hash in reusable:
                embedding = reusable[text_hash]
                reused += 1
            else:
                embedding = next(new_vectors)
                embedded += 1
            records.append(
                ChunkRecord(
                    position=position,
                    heading_path=list(chunk.heading_path),
                    content=chunk.content,
                    embedding=embedding,
                    embedding_model=embedder.model_name,
                    content_hash=text_hash,
                    pinned=chunk.pinned,
                )
            )

        if document is None:
            session.add(
                DocumentRecord(
                    source=source,
                    path=file.path,
                    content_hash=file_hash,
                    chunking=chunking,
                    chunks=records,
                )
            )
            added += 1
        else:
            # Delete the old chunks first, so new ones can take their (document_id, position)
            document.chunks.clear()
            await session.flush()
            document.content_hash = file_hash
            document.chunking = chunking
            document.chunks.extend(records)
            updated += 1

    # Files that are gone: their documents (and, by cascade, chunks) go too
    for document in remaining.values():
        await session.delete(document)

    await session.flush()
    return IndexReport(
        added=added,
        updated=updated,
        unchanged=unchanged,
        removed=len(remaining),
        chunks_embedded=embedded,
        chunks_reused=reused,
    )


def _validate(embedder: Embedder, files: Sequence[SourceFile]) -> None:
    if embedder.dimensions != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"The embedder produces {embedder.dimensions} dimensions, but the database stores "
            f"{EMBEDDING_DIMENSIONS}; a different model needs a migration and a full re-index"
        )
    seen: set[str] = set()
    for file in files:
        if file.path in seen:
            raise ValueError(f"Duplicate file path: {file.path}")
        seen.add(file.path)


def _check_vectors(vectors: Sequence[Vector], *, expected_count: int) -> None:
    """A misbehaving embedder must fail clearly here, not deep inside the database layer."""
    if len(vectors) != expected_count:
        raise ValueError(f"The embedder returned {len(vectors)} vectors for {expected_count} texts")
    if any(len(vector) != EMBEDDING_DIMENSIONS for vector in vectors):
        raise ValueError(
            f"The embedder returned a vector without {EMBEDDING_DIMENSIONS} dimensions"
        )


def _is_up_to_date(
    document: DocumentRecord, file_hash: str, chunking: str, model_name: str
) -> bool:
    """Same file, chunked the same way, embedded by the same model: nothing to do."""
    return (
        document.content_hash == file_hash
        and document.chunking == chunking
        and all(chunk.embedding_model == model_name for chunk in document.chunks)
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
