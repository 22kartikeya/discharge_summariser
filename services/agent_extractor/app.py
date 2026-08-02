"""Clinical Extractor Agent — A2A non-streaming LangGraph server on :8100."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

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
from services.agent_extractor.graph import run_extractor
from services.agent_monitor.service import discover_documents


class ExtractRequest(BaseModel):
    patient_id: str
    files: list[dict[str, Any]] | None = None
    trace_id: str | None = None


def create_app() -> FastAPI:
    settings = get_settings()
    port = settings.ports.agent_extractor
    base_url = f"http://{settings.bind_host}:{port}"

    app = FastAPI(
        title="Clinical Extractor Agent",
        version="0.1.0",
        description="LangGraph extractor — harvest via MCP + discharge-extraction-prompt → ClinicalCase",
    )

    card = build_agent_card(
        name="clinical-extractor",
        description=(
            "Extracts structured ClinicalCase from discharge/lab/bill documents "
            "using MCP Harvester + discharge-extraction-prompt (LangGraph + MemorySaver)."
        ),
        url=base_url,
        streaming=False,
        push_notifications=False,
        skills=[
            AgentSkill(
                id="extract",
                name="Extract clinical case",
                description="Harvest documents and extract ClinicalCase",
                tags=["extractor", "langgraph", "harvester", "prompt"],
            )
        ],
    )

    @app.get("/.well-known/agent.json")
    def agent_card() -> dict[str, Any]:
        live = get_settings()
        public = card.to_public_dict()
        public["url"] = f"http://{live.bind_host}:{live.ports.agent_extractor}"
        public["capabilities"]["streaming"] = False
        return public

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "clinical-extractor",
            "port": get_settings().ports.agent_extractor,
            "framework": "langgraph",
            "llm_mode": get_settings().llm.mode,
        }

    @app.post("/a2a/extract")
    def a2a_extract(
        body: ExtractRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        trace_id = body.trace_id or str(uuid4())
        files = body.files
        if not files:
            discovered = discover_documents(patient_id=body.patient_id)
            if discovered.get("error"):
                err = discovered["error"]
                return error_response(
                    make_error(
                        str(err.get("code") or "INPUT_EMPTY"),
                        str(err.get("message") or err),
                    ),
                    trace_id=trace_id,
                )
            files = list(discovered.get("files") or [])

        result = run_extractor(
            patient_id=body.patient_id,
            files=files,
            trace_id=trace_id,
        )
        if result.get("error"):
            err = result["error"]
            return error_response(
                make_error(
                    str(err.get("code") or "EXTRACT_FAILED"),
                    str(err.get("message") or err),
                    retryable=bool(err.get("retryable")),
                ),
                trace_id=trace_id,
            )
        return success_response(
            {
                "case": result.get("case"),
                "warnings": result.get("warnings") or [],
                "prompt_loaded": result.get("prompt_loaded"),
                "harvested_keys": result.get("harvested_keys") or [],
            },
            trace_id=trace_id,
            status="ok",
        )

    return app


app = create_app()
