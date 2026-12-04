"""POST /api/feedback: a visitor rates an answer 👍/👎."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.http import require_json
from app.modules.feedback.models import Rating
from app.modules.feedback.service import save_feedback

router = APIRouter(tags=["feedback"])


class FeedbackRequest(BaseModel):
    # The id from the answer's "done" event
    request_id: uuid.UUID
    rating: Rating


@router.post(
    "/feedback",
    name="sendFeedback",
    summary="Rate an answer (sending again replaces the rating)",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_json)],
    responses={404: {"description": "No answer with this id that can be rated"}},
)
async def send_feedback(body: FeedbackRequest, request: Request) -> Response:
    sessionmaker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    async with sessionmaker() as session, session.begin():
        saved = await save_feedback(session, body.request_id, body.rating)
    if not saved:
        # The same answer for "unknown" and "not rateable": nothing to learn by probing ids
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No answer to rate")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
