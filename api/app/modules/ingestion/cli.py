"""Index the content folder: `uv run poe index` (CONTENT_DIR picks another folder)."""

import asyncio
import logging

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings, get_settings
from app.db import create_engine
from app.modules.embeddings import create_embedder
from app.modules.ingestion.indexing import IndexReport, index_documents
from app.modules.ingestion.sources import load_markdown_files

logger = logging.getLogger(__name__)

# Name under which the markdown content folder is stored in documents.source
CONTENT_SOURCE = "content"


async def index_content(settings: Settings) -> IndexReport:
    files = load_markdown_files(settings.content_dir)
    embedder = create_embedder(settings)
    engine = create_engine(settings.database_url)
    try:
        # One transaction: either the whole run is saved, or nothing is
        async with async_sessionmaker(engine)() as session, session.begin():
            return await index_documents(session, embedder, source=CONTENT_SOURCE, files=files)
    finally:
        await engine.dispose()


def main() -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(message)s")
    logger.info("Indexing %s ...", settings.content_dir)
    report = asyncio.run(index_content(settings))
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
