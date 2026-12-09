"""Auth: admin sign-in with GitHub OAuth, and admin sessions."""

from app.modules.auth.access import is_admin
from app.modules.auth.models import AdminSessionRecord
from app.modules.auth.port import GitHubOAuthPort, GitHubUser, OAuthError
from app.modules.auth.providers.fake import FakeGitHubOAuth
from app.modules.auth.providers.github import GitHubOAuth
from app.modules.auth.redirects import DEFAULT_ADMIN_PATH, safe_admin_redirect
from app.modules.auth.router import require_admin, router
from app.modules.auth.service import AdminIdentity, start_session
from app.modules.auth.sessions import SESSION_TTL, is_session_active, session_expires_at
from app.modules.auth.tokens import (
    hash_session_token,
    new_oauth_state,
    new_session_token,
    oauth_state_matches,
)

__all__ = [
    "DEFAULT_ADMIN_PATH",
    "SESSION_TTL",
    "AdminIdentity",
    "AdminSessionRecord",
    "FakeGitHubOAuth",
    "GitHubOAuth",
    "GitHubOAuthPort",
    "GitHubUser",
    "OAuthError",
    "hash_session_token",
    "is_admin",
    "is_session_active",
    "new_oauth_state",
    "new_session_token",
    "oauth_state_matches",
    "require_admin",
    "router",
    "safe_admin_redirect",
    "session_expires_at",
    "start_session",
]
