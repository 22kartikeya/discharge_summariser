"""Discharge Monitor Agent — A2A non-streaming server on :8103 (ADK-style).

Framework note: FA5 labels this agent Google ADK. This service implements the
same A2A surface (AgentCard, shared-secret auth, non-streaming JSON message)
using FastAPI + the project `a2a_common` kit, calling Primary MCP Watcher with
Roots — matching IU-6 acceptance without embedding filesystem scans in the agent.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from discharge_ai.a2a_common import (
    AUTH_HEADER,
    AgentSkill,
    build_agent_card,
    error_response,
    make_error,
    require_agent_auth,
    success_response,
)
from discharge_ai.infra.config import get_settings
from services.agent_monitor.service import discover_documents


class DiscoverRequest(BaseModel):
    patient_id: str | None = None
    since_ts: str | None = None
    trace_id: str | None = None


def create_app() -> FastAPI:
    settings = get_settings()
    port = settings.ports.agent_monitor
    base_url = f"http://{settings.bind_host}:{port}"

    app = FastAPI(
        title="Discharge Monitor Agent",
        version="0.1.0",
        description="A2A non-streaming Monitor — discovers discharge files via MCP Roots/Watcher",
    )

    card = build_agent_card(
        name="discharge-monitor",
        description=(
            "Discovers new discharge/lab/bill documents under MCP Roots "
            "via the Clinical Watcher tool (patient_id only)."
        ),
        url=base_url,
        streaming=False,
        push_notifications=False,
        skills=[
            AgentSkill(
                id="discover",
                name="Discover documents",
                description="List DocumentRef files for a patient (or all) via Watcher/Roots",
                tags=["monitor", "roots", "watcher"],
            )
        ],
    )

    @app.get("/.well-known/agent.json")
    def agent_card() -> dict[str, Any]:
        # Refresh URL from live settings
        live = get_settings()
        public = card.to_public_dict()
        public["url"] = f"http://{live.bind_host}:{live.ports.agent_monitor}"
        public["capabilities"]["streaming"] = False
        return public

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "discharge-monitor",
            "port": get_settings().ports.agent_monitor,
            "streaming": False,
            "mcp_primary_url": get_settings().urls.mcp_primary_url,
        }

    @app.post("/a2a/discover")
    def a2a_discover(
        body: DiscoverRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        """Non-streaming A2A discover message → Watcher via Roots."""
        trace_id = body.trace_id
        result = discover_documents(
            patient_id=body.patient_id,
            since_ts=body.since_ts,
        )
        if result.get("error"):
            err = result["error"]
            code = err.get("code") if isinstance(err, dict) else "WATCHER_FAILED"
            message = err.get("message") if isinstance(err, dict) else str(err)
            return error_response(
                make_error(str(code), str(message), retryable=False),
                trace_id=trace_id,
            )
        return success_response(result, trace_id=trace_id, status="ok")

    # Alias used by some A2A clients
    @app.post("/discover")
    def discover_alias(
        body: DiscoverRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        return a2a_discover(body, _token)  # type: ignore[arg-type]

    return app


app = create_app()
