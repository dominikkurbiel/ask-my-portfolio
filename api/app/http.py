"""HTTP helpers shared by the endpoints."""

from fastapi import HTTPException, Request, status

# Sec-Fetch-Site values of a request this site's own pages (or the address bar) started
_OWN_SITE = frozenset({"same-origin", "none"})


async def reject_cross_site(request: Request) -> None:
    """Refuse a request another website made the browser send (Fetch Metadata).

    For a request with no body to check, such as sign-out, a form on another site can still POST
    here: the cookie stays behind (SameSite=Lax), but the response's Set-Cookie would wipe it.
    Browsers say where a request comes from in Sec-Fetch-Site, which pages can't change. A
    request without the header (an older browser, curl) passes: the other protections still hold.
    """
    site = request.headers.get("sec-fetch-site")
    if site is not None and site.lower() not in _OWN_SITE:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Cross-site requests are not allowed")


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
