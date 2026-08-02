"""A2A shared-secret auth — X-Agent-Auth-Token required on every agent request."""

from __future__ import annotations

import os
from typing import Annotated

from fastapi import Header, HTTPException, status

AUTH_HEADER = "X-Agent-Auth-Token"


def expected_token() -> str:
    """Token comes only from env / settings — never hardcode in agents."""
    token = os.getenv("AGENT_AUTH_TOKEN")
    if token:
        return token
    # Fall back to settings (loads .env)
    from discharge_ai.infra.config import get_settings

    return get_settings().auth.token


def verify_agent_token(provided: str | None) -> str:
    """Return token if valid; raise HTTP 401 otherwise. Auth is never optional."""
    if not provided or not provided.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-Agent-Auth-Token",
            headers={"WWW-Authenticate": AUTH_HEADER},
        )
    expected = expected_token()
    if provided.strip() != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-Agent-Auth-Token",
            headers={"WWW-Authenticate": AUTH_HEADER},
        )
    return provided.strip()


async def require_agent_auth(
    x_agent_auth_token: Annotated[str | None, Header(alias=AUTH_HEADER)] = None,
) -> str:
    """FastAPI dependency for A2A agent routes."""
    return verify_agent_token(x_agent_auth_token)
