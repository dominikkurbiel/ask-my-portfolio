"""Who may sign in to the admin panel."""


def is_admin(github_user_id: int, allowed_ids: frozenset[int]) -> bool:
    """Only the GitHub ids on the allowlist (ADMIN_GITHUB_IDS). An empty list lets nobody in."""
    return github_user_id in allowed_ids
