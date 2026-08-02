"""Clinical Validator Agent — A2A LangGraph server on :8101."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from discharge_ai.a2a_common import (
    AgentSkill,
    build_agent_card,
    error_response,
    make_error,
    require_agent_auth,
    success_response,
)
from discharge_ai.infra.config import get_settings
from services.agent_validator.graph import run_validator


class ValidateRequest(BaseModel):
    case: dict[str, Any]
    allow_elicit: bool = False
    trace_id: str | None = None
    elicit_answers: dict[str, Any] | None = Field(
        default=None,
        description="Optional soft-gap answers; used as accept elicitation handler content.",
    )


def create_app() -> FastAPI:
    settings = get_settings()
    port = settings.ports.agent_validator
    base_url = f"http://{settings.bind_host}:{port}"

    app = FastAPI(
        title="Clinical Validator Agent",
        version="0.1.0",
        description=(
            "LangGraph validator — Rules + Elicit + EHR + Secondary risk + Reporter + Push"
        ),
    )

    card = build_agent_card(
        name="clinical-validator",
        description=(
            "Validates ClinicalCase via MCP Rules/EHR, Secondary risk score, "
            "writes Insight Reporter artifacts, and pushes validation_complete."
        ),
        url=base_url,
        streaming=False,
        push_notifications=True,
        skills=[
            AgentSkill(
                id="validate",
                name="Validate clinical case",
                description="Completeness, elicit, EHR, risk, report, push",
                tags=["validator", "langgraph", "mcp", "reporter", "push"],
            )
        ],
    )

    @app.get("/.well-known/agent.json")
    def agent_card() -> dict[str, Any]:
        live = get_settings()
        public = card.to_public_dict()
        public["url"] = f"http://{live.bind_host}:{live.ports.agent_validator}"
        return public

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "clinical-validator",
            "port": get_settings().ports.agent_validator,
            "framework": "langgraph",
            "push_notifications": True,
        }

    @app.post("/a2a/validate")
    def a2a_validate(
        body: ValidateRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        trace_id = body.trace_id or str(uuid4())
        handler = None
        if body.elicit_answers is not None:

            async def _accept(message, response_type, params, context):  # noqa: ANN001
                return body.elicit_answers

            handler = _accept

        result = run_validator(
            case=body.case,
            trace_id=trace_id,
            allow_elicit=body.allow_elicit,
            elicitation_handler=handler,
            skip_push=False,
        )
        if result.get("error"):
            err = result["error"]
            return error_response(
                make_error(
                    str(err.get("code") or "VALIDATE_FAILED"),
                    str(err.get("message") or err),
                    retryable=bool(err.get("retryable")),
                ),
                trace_id=trace_id,
            )
        validation = result.get("result") or {}
        status = result.get("push_status") or "ok"
        return success_response(
            {
                "validation": validation,
                "case": result.get("case"),
                "push_status": status,
                "push_sent": result.get("push_sent"),
                "reporter_invoked": result.get("reporter_invoked"),
                "rules_loaded": result.get("rules_loaded"),
                "warnings": result.get("warnings") or [],
            },
            trace_id=trace_id,
            status=status,
        )

    return app


app = create_app()
