from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Configuration read from environment variables (and a .env file in development)."""

    model_config = SettingsConfigDict(
        # api/.env first, then the repo root .env (shared with docker compose)
        env_file=(".env", "../.env"),
        extra="ignore",
    )

    # Production by default: dev-only features (API docs, debug endpoints) must be switched on
    # explicitly (ENVIRONMENT=development in .env), never left on by a missing variable
    environment: Literal["development", "test", "production"] = "production"
    database_url: str = "postgresql+psycopg://portfolio:portfolio@localhost:5434/ask_my_portfolio"
    log_level: str = "INFO"

    # Local multilingual embedding model (fastembed), trained for search (question -> passage).
    # Chosen with the retrieval eval: the right chunk in the top 5 for 17 of 22 questions, against
    # 14 for paraphrase-multilingual-mpnet-base-v2. Changing it means re-indexing everything.
    embedding_model: str = "google/embeddinggemma-300m"
    # Where downloaded models are kept (outside the repo, survives restarts)
    embedding_cache_dir: Path = Path.home() / ".cache" / "ask-my-portfolio" / "fastembed"

    # Markdown content to index (CV, about me). The real content/ folder is private and
    # git-ignored; tests and CI point this at the public content.example/ folder.
    content_dir: Path = REPO_ROOT / "content"

    # The person the assistant talks about, e.g. "Jane Doe" (used in the system prompt)
    owner_name: str | None = None

    # Claude API. SecretStr: printing or logging the settings shows "**********", not the key
    anthropic_api_key: SecretStr | None = None
    # Fail fast instead of the SDK defaults (10-minute timeout, 2 retries): a visitor is waiting
    anthropic_timeout_seconds: float = 30.0
    anthropic_max_retries: int = 1

    # The address visitors open (the web app; it forwards /api/* here). Builds the OAuth callback
    # URL, which must match the one registered on GitHub. https:// makes cookies Secure.
    public_url: str = "http://localhost:3001"

    # Admin sign-in with a GitHub OAuth App (github.com/settings/developers). Without both values
    # the admin panel can't be signed in to; the rest of the app works as before.
    github_client_id: str | None = None
    github_client_secret: SecretStr | None = None
    # Numeric GitHub user ids allowed into the admin panel, as JSON: ADMIN_GITHUB_IDS=[123]. Ids,
    # not logins: a login can be renamed and then claimed by someone else, an id never changes.
    # Empty (the default) lets nobody in: fail closed.
    admin_github_ids: frozenset[int] = frozenset()


@lru_cache
def get_settings() -> Settings:
    return Settings()
