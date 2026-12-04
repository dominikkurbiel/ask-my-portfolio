"""HTTP helpers shared by the public endpoints."""

from fastapi import HTTPException, Request, status


async def require_json(request: Request) -> None:
    """Reject a body that isn't sent as application/json, before anything else runs.

    FastAPI parses a body without a Content-Type as JSON anyway. Without this check another
    website could make its visitors' browsers POST questions here: a request with no (or a
    text/plain) Content-Type is a CORS "simple request", sent without asking the server first.
    Requiring application/json forces a preflight, which fails because this API sends no CORS
    headers. Our own web app is on the same origin and always sends JSON.
    """
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Send the body as application/json"
        )
