"""Index the content folder: `uv run poe index` (CONTENT_DIR picks another folder)."""

import argparse
import asyncio
import logging
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings, get_settings
from app.db import create_engine
from app.modules.embeddings import Embedder, create_embedder
from app.modules.ingestion.indexing import IndexReport, index_documents
from app.modules.ingestion.sources import SourceFile, load_markdown_files

logger = logging.getLogger(__name__)

# Name under which the markdown content folder is stored in documents.source
CONTENT_SOURCE = "content"


async def index_content(
    settings: Settings,
    embedder: Embedder,
    files: Sequence[SourceFile],
    *,
    allow_empty: bool = False,
) -> IndexReport:
    """Index `files` as the content source and commit, all or nothing."""
    if not files and not allow_empty:
        # An empty folder (e.g. a failed copy on deploy) would otherwise delete the whole index
        raise ValueError(
            "No markdown files to index; refusing to delete every indexed document. "
            "Pass --allow-empty to do it on purpose."
        )

    # Load the model first (a ~1 GB download the first time), so the database transaction
    # below is never left open while the model downloads.
    await embedder.embed_query("warm-up")

    engine = create_engine(settings.database_url)
    try:
        # One transaction: either the whole run is saved, or nothing is
        async with async_sessionmaker(engine)() as session, session.begin():
            return await index_documents(session, embedder, source=CONTENT_SOURCE, files=files)
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the content folder into the database")
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="index even when the folder has no markdown files (deletes every indexed document)",
    )
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(message)s")
    logger.info("Indexing %s ...", settings.content_dir)
    # Files are read before the event loop starts: no blocking I/O inside async code
    files = load_markdown_files(settings.content_dir)
    try:
        report = asyncio.run(
            index_content(settings, create_embedder(settings), files, allow_empty=args.allow_empty)
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    logger.info(
        "Documents: %d added, %d updated, %d unchanged, %d removed. "
        "Chunks: %d embedded, %d reused.",
        report.added,
        report.updated,
        report.unchanged,
        report.removed,
        report.chunks_embedded,
        report.chunks_reused,
    )


if __name__ == "__main__":
    main()
