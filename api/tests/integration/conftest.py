"""A real PostgreSQL + pgvector in Docker (testcontainers), migrated to the latest schema."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic.config import Config
from testcontainers.community.postgres import PostgresContainer

from alembic import command

API_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    with PostgresContainer("pgvector/pgvector:pg17", driver="psycopg") as postgres:
        url = postgres.get_connection_url()
        config = Config(API_DIR / "alembic.ini")
        config.set_main_option("script_location", str(API_DIR / "alembic"))
        config.set_main_option("sqlalchemy.url", url)
        config.attributes["configure_logger"] = False
        command.upgrade(config, "head")
        yield url
