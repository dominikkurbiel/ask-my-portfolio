import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db import create_engine
from app.modules import admin, auth, chat, feedback, health, retrieval
from app.modules.answering import load_owner_rules
from app.modules.assistant import AssistantDependencies
from app.modules.auth import GitHubOAuth, GitHubOAuthPort
from app.modules.embeddings import Embedder, create_embedder
from app.modules.guardrails import RuntimeSettings, load_runtime_settings
from app.modules.llm import LLMProvider, create_llm_provider


def _operation_id(route: APIRoute) -> str:
    # Clean OpenAPI operation ids ("getHealth") -> clean names in the generated TS client
    return route.name


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
    load_settings: Callable[[AsyncSession], Awaitable[RuntimeSettings]] | None = None,
    github: GitHubOAuthPort | None = None,
) -> FastAPI:
    """Composition root: builds the app and wires the modules together.

    Tests pass fakes (embedder, llm, runtime settings, GitHub); by default the real ones are used.
    Without an API key or an owner name the app still runs, but the chat answers
    "assistant_unavailable".
    """
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)
    logger = logging.getLogger("app")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        engine = create_engine(settings.database_url)
        app.state.engine = engine
        # expire_on_commit=False: objects stay readable after commit (async can't lazy-load)
        app.state.sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
        app.state.assistant = _assistant(app.state.sessionmaker)
        logger.info("API started (%s)", settings.environment)
        yield
        await engine.dispose()

    app = FastAPI(
        title="Ask my portfolio API",
        version="0.1.0",
        lifespan=lifespan,
        generate_unique_id_function=_operation_id,
        # Interactive docs only outside production
        docs_url="/api/docs" if settings.environment in ("development", "test") else None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.logger = logger
    app.state.embedder = embedder if embedder is not None else create_embedder(settings)
    app.state.github = github if github is not None else _github(settings)
    # Read once at startup, never per request
    owner_rules = load_owner_rules(settings.content_dir)

    def _assistant(
        sessionmaker: async_sessionmaker[AsyncSession],
    ) -> AssistantDependencies | None:
        provider = llm
        if provider is None and settings.anthropic_api_key is not None:
            provider = create_llm_provider(settings)
        if provider is None or not settings.owner_name:
            logger.warning("The assistant is unavailable: set ANTHROPIC_API_KEY and OWNER_NAME")
            return None
        return AssistantDependencies(
            sessionmaker=sessionmaker,
            embedder=app.state.embedder,
            llm=provider,
            owner_name=settings.owner_name,
            owner_rules=owner_rules,
            load_settings=load_settings or load_runtime_settings,
        )

    # Every endpoint lives under /api: the web app and the API share one origin
    api = APIRouter(prefix="/api")
    api.include_router(health.router)
    api.include_router(chat.router)
    api.include_router(feedback.router)
    api.include_router(auth.router)
    api.include_router(admin.router)
    # Opt-in, so a forgotten or wrong ENVIRONMENT never exposes it in production
    if settings.environment in ("development", "test"):
        api.include_router(retrieval.debug_router)
    app.include_router(api)

    return app


def _github(settings: Settings) -> GitHubOAuthPort | None:
    """The GitHub adapter for admin sign-in, or None when no OAuth App is configured."""
    if not settings.github_client_id or settings.github_client_secret is None:
        return None
    return GitHubOAuth(settings.github_client_id, settings.github_client_secret)


app = create_app()
