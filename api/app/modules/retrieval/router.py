"""Development-only endpoint to try the search by hand (the admin panel gets a real view later)."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_session
from app.modules.embeddings import Embedder
from app.modules.retrieval.search import DEFAULT_LIMIT, EmptyQueryError, search_chunks

router = APIRouter(prefix="/debug", tags=["debug"])


class SearchHit(BaseModel):
    score: float
    source: str
    document_path: str
    heading_path: list[str]
    content: str


@router.get(
    "/search",
    name="debugSearch",
    summary="Search chunks by meaning (development only)",
    # Not part of the public API contract, so it stays out of the OpenAPI schema and TS client
    include_in_schema=False,
)
async def debug_search(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    q: Annotated[str, Query(min_length=1, max_length=500, description="The question")],
    limit: Annotated[int, Query(ge=1, le=20)] = DEFAULT_LIMIT,
) -> list[SearchHit]:
    embedder: Embedder = request.app.state.embedder
    try:
        results = await search_chunks(session, embedder, q, limit=limit)
    except EmptyQueryError as error:  # a query made only of spaces
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The query is empty") from error
    return [
        SearchHit(
            score=round(result.score, 4),
            source=result.source,
            document_path=result.document_path,
            heading_path=list(result.heading_path),
            content=result.content,
        )
        for result in results
    ]
