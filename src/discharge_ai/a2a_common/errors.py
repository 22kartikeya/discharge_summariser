"""A2A error envelopes and response helpers."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from discharge_ai.domain.models import AgentError


def make_error(
    code: str,
    message: str,
    *,
    retryable: bool = False,
    fallback: str | None = None,
    cause: str | None = None,
) -> AgentError:
    return AgentError(
        code=code,
        message=message,
        retryable=retryable,
        fallback=fallback,
        cause=cause,
    )


def error_response(
    error: AgentError,
    *,
    trace_id: str | None = None,
    message_id: str | None = None,
) -> dict[str, Any]:
    """Standard non-streaming A2A error body."""
    return {
        "message_id": message_id or str(uuid4()),
        "role": "agent",
        "parts": [{"type": "data", "data": {"error": error.model_dump()}}],
        "metadata": {
            "trace_id": trace_id,
            "status": "error",
            "error_code": error.code,
        },
    }


def success_response(
    data: dict[str, Any],
    *,
    trace_id: str | None = None,
    message_id: str | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    return {
        "message_id": message_id or str(uuid4()),
        "role": "agent",
        "parts": [{"type": "data", "data": data}],
        "metadata": {"trace_id": trace_id, "status": status},
    }
