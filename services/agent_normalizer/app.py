"""Clinical Normalizer Agent — A2A LangGraph server on :8102."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI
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
from services.agent_normalizer.graph import run_normalizer


class NormalizeRequest(BaseModel):
    case: dict[str, Any]
    trace_id: str | None = None


def create_app() -> FastAPI:
    settings = get_settings()
    port = settings.ports.agent_normalizer
    base_url = f"http://{settings.bind_host}:{port}"

    app = FastAPI(
        title="Clinical Normalizer Agent",
        version="0.1.0",
        description=(
            "LangGraph normalizer — Lang Bridge Sampling translate/abbreviate + canonicalize"
        ),
    )

    card = build_agent_card(
        name="clinical-normalizer",
        description=(
            "Translates and expands abbreviations via MCP Sampling (medical_lang_bridge), "
            "then canonicalizes ClinicalCase fields."
        ),
        url=base_url,
        streaming=False,
        push_notifications=False,
        skills=[
            AgentSkill(
                id="normalize",
                name="Normalize clinical case",
                description="Translate + abbreviate via Sampling; canonicalize YAML keys",
                tags=["normalizer", "langgraph", "sampling", "lang-bridge"],
            )
        ],
    )

    @app.get("/.well-known/agent.json")
    def agent_card() -> dict[str, Any]:
        live = get_settings()
        public = card.to_public_dict()
        public["url"] = f"http://{live.bind_host}:{live.ports.agent_normalizer}"
        return public

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "clinical-normalizer",
            "port": get_settings().ports.agent_normalizer,
            "framework": "langgraph",
            "llm_mode": get_settings().llm.mode,
        }

    @app.post("/a2a/normalize")
    def a2a_normalize(
        body: NormalizeRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        trace_id = body.trace_id or str(uuid4())
        result = run_normalizer(case=body.case, trace_id=trace_id)
        if result.get("error"):
            err = result["error"]
            return error_response(
                make_error(
                    str(err.get("code") or "NORMALIZE_FAILED"),
                    str(err.get("message") or err),
                    retryable=bool(err.get("retryable")),
                ),
                trace_id=trace_id,
            )
        return success_response(
            {
                "case": result.get("case"),
                "translation_confidence": result.get("translation_confidence"),
                "source_language": result.get("source_language"),
                "abbreviations_expanded": result.get("abbreviations_expanded"),
                "sampling_used": result.get("sampling_used"),
                "sampling_model": result.get("sampling_model"),
                "abbrev_prompt_loaded": result.get("abbrev_prompt_loaded"),
                "warnings": result.get("warnings") or [],
            },
            trace_id=trace_id,
            status="ok",
        )

    return app


app = create_app()
