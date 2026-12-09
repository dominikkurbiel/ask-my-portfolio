"""/api/admin/*: what the admin panel reads and changes. Every route needs a signed-in admin."""

import logging
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.http import reject_cross_site
from app.modules.admin.conversations import (
    ConversationDetail,
    ConversationSummary,
    get_conversation,
    list_conversations,
)
from app.modules.admin.dashboard import DEFAULT_DAYS, MAX_DAYS, Dashboard, load_dashboard
from app.modules.admin.pagination import (
    DEFAULT_PAGE_SIZE,
    MAX_PAGE_SIZE,
    InvalidCursorError,
    decode_cursor,
)
from app.modules.admin.settings import (
    AdminSettings,
    SettingsRejected,
    SettingsUpdate,
    read_settings,
)
from app.modules.auth import AdminIdentity, require_admin
from app.modules.guardrails import InvalidSettingsError, prepare_update, save_settings

logger = logging.getLogger(__name__)


async def _no_store(response: Response) -> None:
    # Visitors' questions: never kept by a browser or proxy cache
    response.headers["Cache-Control"] = "no-store"


# The guard is on the router, not on each route: a route added here later can't forget it
router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin), Depends(_no_store)],
    responses={401: {"description": "Not signed in as an admin"}},
)


class ConversationPage(BaseModel):
    items: list[ConversationSummary]
    # Pass as `cursor` to get the next page; null on the last one
    next_cursor: str | None


def _sessionmaker(request: Request) -> async_sessionmaker[AsyncSession]:
    return request.app.state.sessionmaker


@router.get("/dashboard", name="getDashboard", summary="Budget, traffic, costs and items to review")
async def dashboard(
    request: Request, days: Annotated[int, Query(ge=1, le=MAX_DAYS)] = DEFAULT_DAYS
) -> Dashboard:
    async with _sessionmaker(request)() as session:
        return await load_dashboard(session, now=datetime.now(UTC), days=days)


@router.get(
    "/conversations",
    name="listConversations",
    summary="Visitors' conversations, newest first",
    responses={400: {"description": "The cursor is not one this API gave out"}},
)
async def conversations(
    request: Request,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
) -> ConversationPage:
    try:
        after = decode_cursor(cursor) if cursor is not None else None
    except InvalidCursorError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid cursor") from error
    async with _sessionmaker(request)() as session:
        page = await list_conversations(session, limit=limit, after=after)
    return ConversationPage(items=list(page.items), next_cursor=page.next_cursor)


@router.get(
    "/conversations/{conversation_id}",
    name="getConversation",
    summary="One conversation: every question with its answer, trace, cost and rating",
    responses={404: {"description": "No such conversation"}},
)
async def conversation(conversation_id: uuid.UUID, request: Request) -> ConversationDetail:
    async with _sessionmaker(request)() as session:
        detail = await get_conversation(session, conversation_id)
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such conversation")
    return detail


@router.get("/settings", name="getSettings", summary="The runtime settings and the models to pick")
async def settings(request: Request) -> AdminSettings:
    async with _sessionmaker(request)() as session:
        return await read_settings(session)


@router.patch(
    "/settings",
    name="updateSettings",
    summary="Change some runtime settings; all or nothing",
    response_model=AdminSettings,
    # Defence in depth: a cross-site PATCH already fails its CORS preflight
    dependencies=[Depends(reject_cross_site)],
    responses={
        400: {"model": SettingsRejected, "description": "A value is not allowed"},
        403: {"description": "Sent from another website"},
    },
)
async def update_settings(
    update: SettingsUpdate,
    request: Request,
    # The same dependency as the router's guard (FastAPI runs it once): who made the change
    admin: Annotated[AdminIdentity, Depends(require_admin)],
) -> AdminSettings | JSONResponse:
    try:
        prepared = prepare_update(update.model_dump(exclude_unset=True))
    except InvalidSettingsError as error:
        return JSONResponse(
            SettingsRejected(errors=error.errors).model_dump(),
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    async with _sessionmaker(request)() as session:
        async with session.begin():
            await save_settings(session, prepared)
        # Who changed what: settings decide spending, so every change leaves a trace
        if prepared:
            logger.info("Admin %s changed settings: %s", admin.github_login, prepared)
        return await read_settings(session)
