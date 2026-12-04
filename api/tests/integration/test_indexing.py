"""Incremental indexing of markdown files into documents and chunks on a real pgvector database."""

import hashlib
from collections.abc import Sequence

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import REPO_ROOT
from app.modules.embeddings import FakeEmbedder, Vector
from app.modules.ingestion import (
    EMBEDDING_DIMENSIONS,
    ChunkRecord,
    DocumentRecord,
    IndexReport,
    SourceFile,
    chunk_markdown,
    chunking_fingerprint,
    index_documents,
    load_markdown_files,
)

pytestmark = pytest.mark.integration

SOURCE = "test-content"

CV = (
    "# Jan Kowalski\n\n"
    "Inżynier oprogramowania z Łodzi.\n\n"
    "## Experience\n\n"
    "Built a billing service handling payments.\n\n"
    "## Skills\n\n"
    "Python, PostgreSQL, TypeScript.\n"
)
ABOUT = (
    "# About\n\nLubię gęste, dobrze przetestowane systemy.\n\n## Hobbies\n\nClimbing and chess.\n"
)


class SpyEmbedder:
    """Delegates to FakeEmbedder and records every batch of texts sent to embed_documents."""

    def __init__(
        self,
        *,
        model_name: str = FakeEmbedder.model_name,
        dimensions: int = EMBEDDING_DIMENSIONS,
    ) -> None:
        self._fake = FakeEmbedder(dimensions=dimensions)
        self._model_name = model_name
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._fake.dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.calls.append(list(texts))
        return await self._fake.embed_documents(texts)

    async def embed_query(self, text: str) -> Vector:
        return await self._fake.embed_query(text)

    @property
    def embedded_texts(self) -> list[str]:
        return [text for call in self.calls for text in call]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def files(**by_path: str) -> list[SourceFile]:
    return [SourceFile(path=path, text=text) for path, text in by_path.items()]


async def documents(session: AsyncSession, source: str = SOURCE) -> list[DocumentRecord]:
    result = await session.scalars(
        select(DocumentRecord)
        .where(DocumentRecord.source == source)
        .order_by(DocumentRecord.path)
        .execution_options(populate_existing=True)
    )
    return list(result)


async def document(session: AsyncSession, path: str, source: str = SOURCE) -> DocumentRecord:
    found = await session.scalar(
        select(DocumentRecord)
        .where(DocumentRecord.source == source, DocumentRecord.path == path)
        .execution_options(populate_existing=True)
    )
    assert found is not None, f"document {source}/{path} not found"
    return found


async def chunks_of(session: AsyncSession, document_id: int) -> list[ChunkRecord]:
    result = await session.scalars(
        select(ChunkRecord)
        .where(ChunkRecord.document_id == document_id)
        .order_by(ChunkRecord.position)
        .execution_options(populate_existing=True)
    )
    return list(result)


async def count_chunks(session: AsyncSession, document_id: int) -> int:
    count = await session.scalar(
        select(func.count()).select_from(ChunkRecord).where(ChunkRecord.document_id == document_id)
    )
    return count or 0


# First run: new files


async def test_new_file_creates_document_with_source_path_and_file_hash(
    session: AsyncSession,
) -> None:
    embedder = SpyEmbedder()

    await index_documents(session, embedder, source=SOURCE, files=files(**{"cv.md": CV}))

    stored = await documents(session)
    assert [(doc.source, doc.path, doc.content_hash) for doc in stored] == [
        (SOURCE, "cv.md", sha256(CV))
    ]


async def test_new_file_stores_one_chunk_per_markdown_chunk_in_order(
    session: AsyncSession,
) -> None:
    embedder = SpyEmbedder()
    expected = chunk_markdown(CV)

    await index_documents(session, embedder, source=SOURCE, files=files(**{"cv.md": CV}))

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert [
        (chunk.position, tuple(chunk.heading_path), chunk.content, chunk.content_hash)
        for chunk in stored
    ] == [
        (position, chunk.heading_path, chunk.content, sha256(chunk.text))
        for position, chunk in enumerate(expected)
    ]


async def test_new_chunks_record_the_embedder_model_name(session: AsyncSession) -> None:
    embedder = SpyEmbedder(model_name="spy-model-v1")

    await index_documents(session, embedder, source=SOURCE, files=files(**{"cv.md": CV}))

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert stored
    assert {chunk.embedding_model for chunk in stored} == {"spy-model-v1"}


async def test_stored_embedding_is_embedding_of_heading_path_plus_content(
    session: AsyncSession,
) -> None:
    embedder = SpyEmbedder()
    fake = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)
    expected = chunk_markdown(CV)

    await index_documents(session, embedder, source=SOURCE, files=files(**{"cv.md": CV}))

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert len(stored) == len(expected)
    for record, chunk in zip(stored, expected, strict=True):
        [vector] = await fake.embed_documents([chunk.text])
        assert [float(x) for x in record.embedding] == pytest.approx(vector, abs=1e-6)


async def test_max_chars_is_passed_to_chunking(session: AsyncSession) -> None:
    embedder = SpyEmbedder()
    long_section = "# Long\n\n" + "\n\n".join(f"Paragraph number {i} here." for i in range(10))
    expected = chunk_markdown(long_section, max_chars=60)

    await index_documents(
        session, embedder, source=SOURCE, files=files(**{"long.md": long_section}), max_chars=60
    )

    stored = await chunks_of(session, (await document(session, "long.md")).id)
    assert len(expected) > 1
    assert [chunk.content for chunk in stored] == [chunk.content for chunk in expected]


async def test_first_run_report_counts_added_documents_and_embedded_chunks(
    session: AsyncSession,
) -> None:
    embedder = SpyEmbedder()
    total_chunks = len(chunk_markdown(CV)) + len(chunk_markdown(ABOUT))

    report = await index_documents(
        session, embedder, source=SOURCE, files=files(**{"cv.md": CV, "about.md": ABOUT})
    )

    assert report == IndexReport(
        added=2, updated=0, unchanged=0, removed=0, chunks_embedded=total_chunks, chunks_reused=0
    )
    assert len(embedder.embedded_texts) == total_chunks


async def test_polish_characters_survive_the_round_trip(session: AsyncSession) -> None:
    embedder = SpyEmbedder()
    text = "# Zażółć gęślą jaźń\n\nŁódź i Kraków — Gdańsk.\n"

    await index_documents(session, embedder, source=SOURCE, files=files(**{"pl.md": text}))

    stored = await chunks_of(session, (await document(session, "pl.md")).id)
    assert [(tuple(c.heading_path), c.content) for c in stored] == [
        (("Zażółć gęślą jaźń",), "Łódź i Kraków — Gdańsk.")
    ]


async def test_empty_file_list_does_nothing(session: AsyncSession) -> None:
    embedder = SpyEmbedder()

    report = await index_documents(session, embedder, source=SOURCE, files=[])

    assert report == IndexReport(
        added=0, updated=0, unchanged=0, removed=0, chunks_embedded=0, chunks_reused=0
    )
    assert embedder.calls == []
    assert await documents(session) == []


# Second run: unchanged files


async def test_unchanged_files_are_not_embedded_again(session: AsyncSession) -> None:
    content = files(**{"cv.md": CV, "about.md": ABOUT})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)
    embedder = SpyEmbedder()

    await index_documents(session, embedder, source=SOURCE, files=content)

    assert embedder.calls == []


async def test_unchanged_files_report_only_unchanged(session: AsyncSession) -> None:
    content = files(**{"cv.md": CV, "about.md": ABOUT})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)

    report = await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)

    assert report == IndexReport(
        added=0, updated=0, unchanged=2, removed=0, chunks_embedded=0, chunks_reused=0
    )


async def test_unchanged_files_keep_document_and_chunk_ids(session: AsyncSession) -> None:
    content = files(**{"cv.md": CV, "about.md": ABOUT})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)
    before = {
        doc.id: [chunk.id for chunk in await chunks_of(session, doc.id)]
        for doc in await documents(session)
    }

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)

    after = {
        doc.id: [chunk.id for chunk in await chunks_of(session, doc.id)]
        for doc in await documents(session)
    }
    assert after == before


# Changed files

ORIGINAL = (
    "# Doc\n\n"
    "## Alpha\n\nAlpha text stays.\n\n"
    "## Beta\n\nBeta text before.\n\n"
    "## Gamma\n\nGamma text stays.\n"
)
# A new section is inserted first (so Alpha and Gamma move) and Beta is edited
CHANGED = (
    "# Doc\n\n"
    "## New\n\nA brand new section.\n\n"
    "## Alpha\n\nAlpha text stays.\n\n"
    "## Beta\n\nBeta text after the edit.\n\n"
    "## Gamma\n\nGamma text stays.\n"
)


async def test_changed_file_chunks_are_replaced_to_match_new_text(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"d.md": ORIGINAL}))
    expected = chunk_markdown(CHANGED)

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"d.md": CHANGED}))

    stored = await chunks_of(session, (await document(session, "d.md")).id)
    assert [
        (chunk.position, tuple(chunk.heading_path), chunk.content, chunk.content_hash)
        for chunk in stored
    ] == [
        (position, chunk.heading_path, chunk.content, sha256(chunk.text))
        for position, chunk in enumerate(expected)
    ]


async def test_changed_file_updates_document_content_hash(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"d.md": ORIGINAL}))

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"d.md": CHANGED}))

    assert (await document(session, "d.md")).content_hash == sha256(CHANGED)


async def test_changed_file_embeds_only_new_or_changed_chunk_texts(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"d.md": ORIGINAL}))
    embedder = SpyEmbedder()
    old_texts = {chunk.text for chunk in chunk_markdown(ORIGINAL)}
    new_texts = [chunk.text for chunk in chunk_markdown(CHANGED) if chunk.text not in old_texts]

    await index_documents(session, embedder, source=SOURCE, files=files(**{"d.md": CHANGED}))

    assert len(new_texts) == 2  # "New" section and the edited "Beta"
    assert sorted(embedder.embedded_texts) == sorted(new_texts)


async def test_changed_file_reused_chunks_keep_correct_embeddings(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"d.md": ORIGINAL}))
    fake = FakeEmbedder(dimensions=EMBEDDING_DIMENSIONS)
    expected = chunk_markdown(CHANGED)

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"d.md": CHANGED}))

    stored = await chunks_of(session, (await document(session, "d.md")).id)
    assert len(stored) == len(expected)
    for record, chunk in zip(stored, expected, strict=True):
        [vector] = await fake.embed_documents([chunk.text])
        assert [float(x) for x in record.embedding] == pytest.approx(vector, abs=1e-6)


async def test_changed_file_report_counts_updated_embedded_and_reused(
    session: AsyncSession,
) -> None:
    content = {"d.md": ORIGINAL, "about.md": ABOUT}
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**content))

    report = await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{**content, "d.md": CHANGED})
    )

    # CHANGED has 4 chunks ("Doc" has no body): New + Beta are embedded, Alpha + Gamma reused
    assert report == IndexReport(
        added=0, updated=1, unchanged=1, removed=0, chunks_embedded=2, chunks_reused=2
    )


async def test_reordered_sections_reuse_every_embedding(session: AsyncSession) -> None:
    original = "## One\n\nFirst.\n\n## Two\n\nSecond.\n"
    reordered = "## Two\n\nSecond.\n\n## One\n\nFirst.\n"
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"r.md": original}))
    embedder = SpyEmbedder()

    report = await index_documents(
        session, embedder, source=SOURCE, files=files(**{"r.md": reordered})
    )

    assert embedder.embedded_texts == []
    assert report == IndexReport(
        added=0, updated=1, unchanged=0, removed=0, chunks_embedded=0, chunks_reused=2
    )
    stored = await chunks_of(session, (await document(session, "r.md")).id)
    assert [(c.position, c.content) for c in stored] == [(0, "Second."), (1, "First.")]


# Batching


async def test_each_added_document_is_embedded_in_at_most_one_call(
    session: AsyncSession,
) -> None:
    embedder = SpyEmbedder()

    await index_documents(
        session, embedder, source=SOURCE, files=files(**{"cv.md": CV, "about.md": ABOUT})
    )

    assert len(chunk_markdown(CV)) > 1
    assert len(embedder.calls) <= 2


async def test_a_changed_document_is_embedded_in_at_most_one_call(session: AsyncSession) -> None:
    content = {"d.md": ORIGINAL, "about.md": ABOUT}
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**content))
    embedder = SpyEmbedder()

    await index_documents(
        session, embedder, source=SOURCE, files=files(**{**content, "d.md": CHANGED})
    )

    assert len(embedder.calls) == 1


# Removed files and other sources


async def test_file_missing_from_input_is_removed_with_its_chunks(session: AsyncSession) -> None:
    await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": CV, "about.md": ABOUT})
    )
    about_id = (await document(session, "about.md")).id

    report = await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": CV})
    )

    assert report == IndexReport(
        added=0, updated=0, unchanged=1, removed=1, chunks_embedded=0, chunks_reused=0
    )
    assert [doc.path for doc in await documents(session)] == ["cv.md"]
    assert await count_chunks(session, about_id) == 0


async def test_documents_of_another_source_are_never_touched(session: AsyncSession) -> None:
    await index_documents(
        session,
        SpyEmbedder(),
        source="other-source",
        files=files(**{"cv.md": CV, "about.md": ABOUT}),
    )
    before = {
        doc.path: (doc.id, doc.content_hash, [c.id for c in await chunks_of(session, doc.id)])
        for doc in await documents(session, "other-source")
    }

    report = await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": ORIGINAL})
    )

    after = {
        doc.path: (doc.id, doc.content_hash, [c.id for c in await chunks_of(session, doc.id)])
        for doc in await documents(session, "other-source")
    }
    assert after == before
    assert report.added == 1
    assert report.removed == 0


# Embedding model changes


async def test_changed_embedding_model_reembeds_unchanged_file_fully(
    session: AsyncSession,
) -> None:
    content = files(**{"cv.md": CV, "about.md": ABOUT})
    total_chunks = len(chunk_markdown(CV)) + len(chunk_markdown(ABOUT))
    await index_documents(session, SpyEmbedder(model_name="model-a"), source=SOURCE, files=content)
    embedder = SpyEmbedder(model_name="model-b")

    report = await index_documents(session, embedder, source=SOURCE, files=content)

    assert report == IndexReport(
        added=0, updated=2, unchanged=0, removed=0, chunks_embedded=total_chunks, chunks_reused=0
    )
    assert len(embedder.embedded_texts) == total_chunks


async def test_changed_embedding_model_is_stored_on_every_chunk(session: AsyncSession) -> None:
    content = files(**{"cv.md": CV})
    await index_documents(session, SpyEmbedder(model_name="model-a"), source=SOURCE, files=content)

    await index_documents(session, SpyEmbedder(model_name="model-b"), source=SOURCE, files=content)

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert stored
    assert {chunk.embedding_model for chunk in stored} == {"model-b"}


async def test_changed_file_with_new_model_does_not_reuse_old_model_embeddings(
    session: AsyncSession,
) -> None:
    await index_documents(
        session, SpyEmbedder(model_name="model-a"), source=SOURCE, files=files(**{"d.md": ORIGINAL})
    )
    embedder = SpyEmbedder(model_name="model-b")

    report = await index_documents(
        session, embedder, source=SOURCE, files=files(**{"d.md": CHANGED})
    )

    expected_texts = [chunk.text for chunk in chunk_markdown(CHANGED)]
    assert sorted(embedder.embedded_texts) == sorted(expected_texts)
    assert report.chunks_reused == 0
    assert report.chunks_embedded == len(expected_texts)


# Invalid input


async def test_embedder_with_wrong_dimensions_raises_before_writing(
    session: AsyncSession,
) -> None:
    embedder = SpyEmbedder(dimensions=EMBEDDING_DIMENSIONS + 1)

    with pytest.raises(ValueError, match="dimension"):
        await index_documents(session, embedder, source=SOURCE, files=files(**{"cv.md": CV}))

    assert embedder.calls == []
    assert await documents(session) == []


async def test_duplicate_paths_raise_before_writing(session: AsyncSession) -> None:
    embedder = SpyEmbedder()
    duplicated = [SourceFile(path="cv.md", text=CV), SourceFile(path="cv.md", text=ABOUT)]

    with pytest.raises(ValueError, match=r"cv\.md"):
        await index_documents(session, embedder, source=SOURCE, files=duplicated)

    assert embedder.calls == []
    assert await documents(session) == []


# Files without chunks


async def test_file_without_chunks_is_stored_as_document_with_no_chunks(
    session: AsyncSession,
) -> None:
    headings_only = "# Title\n\n## Empty section\n"
    embedder = SpyEmbedder()

    report = await index_documents(
        session, embedder, source=SOURCE, files=files(**{"empty.md": headings_only})
    )

    stored = await document(session, "empty.md")
    assert stored.content_hash == sha256(headings_only)
    assert await count_chunks(session, stored.id) == 0
    assert embedder.embedded_texts == []
    assert report == IndexReport(
        added=1, updated=0, unchanged=0, removed=0, chunks_embedded=0, chunks_reused=0
    )


async def test_file_without_chunks_is_unchanged_on_next_run(session: AsyncSession) -> None:
    content = files(**{"empty.md": "# Title\n\n## Empty section\n"})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)
    embedder = SpyEmbedder()

    report = await index_documents(session, embedder, source=SOURCE, files=content)

    assert embedder.calls == []
    assert report == IndexReport(
        added=0, updated=0, unchanged=1, removed=0, chunks_embedded=0, chunks_reused=0
    )


# Sample content end to end


async def test_sample_content_chunks_all_have_heading_paths(session: AsyncSession) -> None:
    sample = load_markdown_files(REPO_ROOT / "content.example")

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=sample)

    stored = [
        chunk for doc in await documents(session) for chunk in await chunks_of(session, doc.id)
    ]
    assert stored
    assert all(chunk.heading_path for chunk in stored)


async def test_sample_content_has_billing_service_chunk(session: AsyncSession) -> None:
    sample = load_markdown_files(REPO_ROOT / "content.example")

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=sample)

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert any(chunk.heading_path[-1] == "Billing service" for chunk in stored)


class ShortEmbedder(SpyEmbedder):
    """Returns one vector too few, like a buggy or truncating embedding service."""

    async def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return (await super().embed_documents(texts))[:-1]


async def test_embedder_returning_too_few_vectors_raises_a_clear_error(
    session: AsyncSession,
) -> None:
    with pytest.raises(ValueError, match="vectors for"):
        await index_documents(session, ShortEmbedder(), source=SOURCE, files=files(**{"cv.md": CV}))


# Chunking settings changes

# One section whose paragraphs fit in 1500 characters together, but not in 60
LONG_SECTION = "# Długi rozdział\n\n" + "\n\n".join(
    f"Akapit numer {i}: zażółć gęślą jaźń." for i in range(10)
)


async def test_new_document_stores_chunking_fingerprint_of_max_chars_used(
    session: AsyncSession,
) -> None:
    embedder = SpyEmbedder()

    await index_documents(
        session, embedder, source=SOURCE, files=files(**{"cv.md": CV}), max_chars=1200
    )

    assert (await document(session, "cv.md")).chunking == chunking_fingerprint(1200)


async def test_identical_file_with_new_max_chars_is_reported_as_updated(
    session: AsyncSession,
) -> None:
    content = files(**{"long.md": LONG_SECTION})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content, max_chars=1500)

    report = await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=content, max_chars=60
    )

    assert report.updated == 1
    assert report.unchanged == 0


async def test_identical_file_with_new_max_chars_is_rechunked_to_match_new_setting(
    session: AsyncSession,
) -> None:
    content = files(**{"long.md": LONG_SECTION})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content, max_chars=1500)
    expected = chunk_markdown(LONG_SECTION, max_chars=60)

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content, max_chars=60)

    stored = await chunks_of(session, (await document(session, "long.md")).id)
    assert len(chunk_markdown(LONG_SECTION, max_chars=1500)) == 1
    assert len(expected) > 1
    assert [
        (chunk.position, tuple(chunk.heading_path), chunk.content, chunk.content_hash)
        for chunk in stored
    ] == [
        (position, chunk.heading_path, chunk.content, sha256(chunk.text))
        for position, chunk in enumerate(expected)
    ]


async def test_identical_file_with_new_max_chars_stores_new_fingerprint(
    session: AsyncSession,
) -> None:
    content = files(**{"long.md": LONG_SECTION})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content, max_chars=1500)

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content, max_chars=60)

    assert (await document(session, "long.md")).chunking == chunking_fingerprint(60)


async def test_rechunking_reuses_embeddings_of_chunks_with_identical_text(
    session: AsyncSession,
) -> None:
    # Every CV section is far below 1000 characters, so both settings give the same chunks
    content = files(**{"cv.md": CV})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content, max_chars=1500)
    embedder = SpyEmbedder()

    report = await index_documents(session, embedder, source=SOURCE, files=content, max_chars=1000)

    assert report == IndexReport(
        added=0,
        updated=1,
        unchanged=0,
        removed=0,
        chunks_embedded=0,
        chunks_reused=len(chunk_markdown(CV, max_chars=1000)),
    )
    assert embedder.embedded_texts == []


async def test_document_stored_with_another_chunker_version_is_rechunked(
    session: AsyncSession,
) -> None:
    content = files(**{"cv.md": CV})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)
    stored = await document(session, "cv.md")
    stored.chunking = "old-chunker"
    await session.flush()

    report = await index_documents(session, SpyEmbedder(), source=SOURCE, files=content)

    assert report.updated == 1
    assert report.unchanged == 0
    assert (await document(session, "cv.md")).chunking == chunking_fingerprint(1500)


async def test_identical_files_with_same_max_chars_stay_unchanged(
    session: AsyncSession,
) -> None:
    content = files(**{"cv.md": CV, "about.md": ABOUT})
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=content, max_chars=1000)
    embedder = SpyEmbedder()

    report = await index_documents(session, embedder, source=SOURCE, files=content, max_chars=1000)

    assert report == IndexReport(
        added=0, updated=0, unchanged=2, removed=0, chunks_embedded=0, chunks_reused=0
    )
    assert embedder.calls == []


# Pinned sections (<!-- pin -->)

PROFILE = (
    "# Jan Kowalski\n\n## Profil\n\nInżynier z 8 latami doświadczenia.\n\n## Skills\n\nPython.\n"
)
PINNED_PROFILE = (
    "# Jan Kowalski\n\n## Profil\n<!-- pin -->\n\nInżynier z 8 latami doświadczenia.\n\n"
    "## Skills\n\nPython.\n"
)


def pinned_by_heading(stored: list[ChunkRecord]) -> list[tuple[tuple[str, ...], bool]]:
    return [(tuple(chunk.heading_path), chunk.pinned) for chunk in stored]


async def test_new_file_stores_the_pinned_flag_of_each_chunk(session: AsyncSession) -> None:
    await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": PINNED_PROFILE})
    )

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert pinned_by_heading(stored) == [
        (("Jan Kowalski", "Profil"), True),
        (("Jan Kowalski", "Skills"), False),
    ]


async def test_file_without_markers_stores_no_pinned_chunks(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": CV}))

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert stored
    assert not any(chunk.pinned for chunk in stored)


async def test_every_piece_of_a_split_pinned_section_is_stored_as_pinned(
    session: AsyncSession,
) -> None:
    pinned_long = LONG_SECTION.replace("\n\n", "\n<!-- pin -->\n\n", 1)

    await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"long.md": pinned_long}), max_chars=60
    )

    stored = await chunks_of(session, (await document(session, "long.md")).id)
    assert len(stored) > 1
    assert all(chunk.pinned for chunk in stored)


async def test_adding_a_pin_marker_pins_the_chunk_on_the_next_run(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": PROFILE}))

    await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": PINNED_PROFILE})
    )

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert pinned_by_heading(stored) == [
        (("Jan Kowalski", "Profil"), True),
        (("Jan Kowalski", "Skills"), False),
    ]


async def test_adding_a_pin_marker_reuses_every_embedding(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": PROFILE}))
    embedder = SpyEmbedder()

    report = await index_documents(
        session, embedder, source=SOURCE, files=files(**{"cv.md": PINNED_PROFILE})
    )

    assert embedder.embedded_texts == []
    assert report == IndexReport(
        added=0, updated=1, unchanged=0, removed=0, chunks_embedded=0, chunks_reused=2
    )


async def test_adding_a_pin_marker_keeps_the_stored_embedding(session: AsyncSession) -> None:
    await index_documents(session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": PROFILE}))
    before = [
        (chunk.content_hash, [float(x) for x in chunk.embedding])
        for chunk in await chunks_of(session, (await document(session, "cv.md")).id)
    ]

    await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": PINNED_PROFILE})
    )

    after = [
        (chunk.content_hash, [float(x) for x in chunk.embedding])
        for chunk in await chunks_of(session, (await document(session, "cv.md")).id)
    ]
    assert after == before


async def test_removing_the_pin_marker_unpins_the_chunk(session: AsyncSession) -> None:
    await index_documents(
        session, SpyEmbedder(), source=SOURCE, files=files(**{"cv.md": PINNED_PROFILE})
    )
    embedder = SpyEmbedder()

    report = await index_documents(
        session, embedder, source=SOURCE, files=files(**{"cv.md": PROFILE})
    )

    stored = await chunks_of(session, (await document(session, "cv.md")).id)
    assert not any(chunk.pinned for chunk in stored)
    assert embedder.embedded_texts == []
    assert report.chunks_reused == 2


async def test_sample_content_pins_only_the_profile_section(session: AsyncSession) -> None:
    sample = load_markdown_files(REPO_ROOT / "content.example")

    await index_documents(session, SpyEmbedder(), source=SOURCE, files=sample)

    pinned = [
        (doc.path, tuple(chunk.heading_path))
        for doc in await documents(session)
        for chunk in await chunks_of(session, doc.id)
        if chunk.pinned
    ]
    assert pinned
    assert {(path, heading_path[-1]) for path, heading_path in pinned} == {("cv.md", "Profile")}
