"""Summary Generator Agent — A2A streaming server on :8104 (ADK-style).

Framework note: FA5 labels this Google ADK streaming. This service implements
the same A2A surface (AgentCard streaming=True, push producer, section events)
via FastAPI StreamingResponse + a2a_common, loading MCP summary-generation-prompt.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from discharge_ai.a2a_common import (
    AgentSkill,
    build_agent_card,
    error_response,
    make_error,
    require_agent_auth,
    success_response,
)
from discharge_ai.infra.config import get_settings
from services.agent_summary.service import (
    gate_allows_summary,
    iter_summary_events,
    load_summary_prompt,
    run_summary,
)


class SummarizeRequest(BaseModel):
    case: dict[str, Any]
    validation: dict[str, Any]
    audience: str = "patient"
    trace_id: str | None = None


def create_app() -> FastAPI:
    settings = get_settings()
    port = settings.ports.agent_summary
    base_url = f"http://{settings.bind_host}:{port}"

    app = FastAPI(
        title="Summary Generator Agent",
        version="0.1.0",
        description=(
            "ADK-style streaming summary — patient→meds→labs→bill→instructions + push"
        ),
    )

    card = build_agent_card(
        name="summary-generator",
        description=(
            "Streams a patient-friendly discharge summary when validation gate is open; "
            "refuses when blocked/needs_hitl; pushes summary_complete."
        ),
        url=base_url,
        streaming=True,
        push_notifications=True,
        skills=[
            AgentSkill(
                id="summarize",
                name="Stream discharge summary",
                description="Section-ordered streaming summary with HITL-2 gate",
                tags=["summary", "streaming", "adk", "push"],
            )
        ],
    )

    @app.get("/.well-known/agent.json")
    def agent_card() -> dict[str, Any]:
        live = get_settings()
        public = card.to_public_dict()
        public["url"] = f"http://{live.bind_host}:{live.ports.agent_summary}"
        public["capabilities"]["streaming"] = True
        public["capabilities"]["pushNotifications"] = True
        return public

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "summary-generator",
            "port": get_settings().ports.agent_summary,
            "framework": "adk-style",
            "streaming": True,
            "push_notifications": True,
        }

    @app.post("/a2a/summarize")
    def a2a_summarize(
        body: SummarizeRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        """Non-collect convenience: returns final summary (still gates). Prefer /stream."""
        trace_id = body.trace_id or str(uuid4())
        allowed, reason = gate_allows_summary(body.validation)
        if not allowed:
            return error_response(
                make_error(
                    "SUMMARY_REFUSED_BLOCKED",
                    f"Summary refused: {reason}",
                    retryable=False,
                ),
                trace_id=trace_id,
            )
        result = run_summary(
            case=body.case,
            validation=body.validation,
            audience=body.audience,
            trace_id=trace_id,
            skip_push=False,
        )
        if result.get("error"):
            err = result["error"]
            return error_response(
                make_error(
                    str(err.get("code") or "SUMMARY_FAILED"),
                    str(err.get("message") or err),
                    retryable=bool(err.get("retryable")),
                ),
                trace_id=trace_id,
            )
        return success_response(
            {
                "summary": result.get("summary"),
                "section_order": result.get("section_order"),
                "prompt_loaded": result.get("prompt_loaded"),
                "push_sent": result.get("push_sent"),
            },
            trace_id=trace_id,
            status="ok",
        )

    @app.post("/a2a/summarize/stream")
    async def a2a_summarize_stream(
        body: SummarizeRequest,
        _token: str = Depends(require_agent_auth),
    ) -> StreamingResponse:
        """NDJSON stream of section_start/delta/end + final (+ push_sent)."""
        trace_id = body.trace_id or str(uuid4())
        allowed, reason = gate_allows_summary(body.validation)
        risk = (body.validation or {}).get("risk") or {}
        risk_level = str(risk.get("level") or "Low")

        async def event_gen():
            if not allowed:
                payload = {
                    "event": "error",
                    "error": {
                        "code": "SUMMARY_REFUSED_BLOCKED",
                        "message": f"Summary refused: {reason}",
                        "retryable": False,
                    },
                    "trace_id": trace_id,
                }
                yield json.dumps(payload) + "\n"
                return
            try:
                prompt_text = await load_summary_prompt(
                    risk_level=risk_level, audience=body.audience
                )
            except Exception as exc:  # noqa: BLE001
                yield json.dumps(
                    {
                        "event": "error",
                        "error": {
                            "code": "PROMPT_LOAD_FAILED",
                            "message": str(exc),
                            "retryable": True,
                        },
                        "trace_id": trace_id,
                    }
                ) + "\n"
                return

            for ev in iter_summary_events(
                case=body.case,
                validation=body.validation,
                audience=body.audience,
                trace_id=trace_id,
                prompt_text=prompt_text,
                skip_push=False,
            ):
                yield json.dumps(ev) + "\n"
                await asyncio.sleep(0)

        return StreamingResponse(
            event_gen(),
            media_type="application/x-ndjson",
            headers={
                "X-Trace-Id": trace_id,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
