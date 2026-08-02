"""Host Orchestrator A2A + push webhook + Gradio on :8083."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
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
from services.orchestrator.pipeline import (
    PIPELINE_STAGES,
    PipelineDeps,
    agent_base_urls,
    process_patient,
)

# In-memory push inbox (Host consumes validation_complete / summary_complete)
_PUSH_INBOX: list[dict[str, Any]] = []


def get_push_inbox() -> list[dict[str, Any]]:
    return _PUSH_INBOX


def clear_push_inbox() -> None:
    _PUSH_INBOX.clear()


class ProcessRequest(BaseModel):
    patient_id: str
    trace_id: str | None = None
    allow_elicit: bool = False
    use_fixture_case: bool = Field(
        default=False,
        description="After Monitor discover, use tests/fixtures case (lab/demo).",
    )


def create_app(*, deps: PipelineDeps | None = None) -> FastAPI:
    settings = get_settings()
    port = settings.ports.host_orchestrator
    base_url = f"http://{settings.bind_host}:{port}"
    fixed_deps = deps

    app = FastAPI(
        title="Host Orchestrator",
        version="0.1.0",
        description=(
            "ADK-style A2A hub — frozen pipeline Monitor→Extract→Normalize→Validate→"
            "Index→Gate→Summary; push consumer; Gradio trigger."
        ),
    )

    card = build_agent_card(
        name="host-orchestrator",
        description=(
            "Enforces FA5 pipeline order, consumes push events, Gradio Process patient."
        ),
        url=base_url,
        streaming=False,
        push_notifications=True,
        skills=[
            AgentSkill(
                id="process",
                name="Process patient",
                description="Run full discharge pipeline for one patient_id",
                tags=["host", "orchestrator", "pipeline"],
            )
        ],
    )

    @app.get("/.well-known/agent.json")
    def agent_card() -> dict[str, Any]:
        live = get_settings()
        public = card.to_public_dict()
        public["url"] = f"http://{live.bind_host}:{live.ports.host_orchestrator}"
        public["capabilities"]["pushNotifications"] = True
        public["pipeline_order"] = list(PIPELINE_STAGES)
        public["agent_urls"] = agent_base_urls()
        return public

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "host-orchestrator",
            "port": get_settings().ports.host_orchestrator,
            "pipeline_order": list(PIPELINE_STAGES),
            "push_inbox_size": len(_PUSH_INBOX),
            "agent_urls": agent_base_urls(),
        }

    @app.post("/push")
    async def push_webhook(request: Request) -> dict[str, Any]:
        """Consume A2A push events (validation_complete / summary_complete)."""
        payload = await request.json()
        _PUSH_INBOX.append(payload)
        return {"accepted": True, "count": len(_PUSH_INBOX)}

    @app.get("/push/inbox")
    def push_inbox(_token: str = Depends(require_agent_auth)) -> dict[str, Any]:
        return {"events": list(_PUSH_INBOX)}

    @app.post("/a2a/process")
    def a2a_process(
        body: ProcessRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        trace_id = body.trace_id or str(uuid4())
        run_deps = fixed_deps or PipelineDeps(push_events=_PUSH_INBOX)
        # Share inbox with deps
        if fixed_deps is None:
            run_deps.push_events = _PUSH_INBOX
        else:
            run_deps = PipelineDeps(
                discover=fixed_deps.discover,
                extract=fixed_deps.extract,
                normalize=fixed_deps.normalize,
                validate=fixed_deps.validate,
                index=fixed_deps.index,
                summarize=fixed_deps.summarize,
                faiss_store=fixed_deps.faiss_store,
                push_events=_PUSH_INBOX,
                skip_push=fixed_deps.skip_push,
                seed_case=fixed_deps.seed_case,
            )
        out = process_patient(
            body.patient_id,
            trace_id=trace_id,
            allow_elicit=body.allow_elicit,
            deps=run_deps,
            use_fixture_case=body.use_fixture_case,
        )
        if out.get("error"):
            err = out["error"]
            return error_response(
                make_error(
                    str(err.get("code") or "PIPELINE_FAILED"),
                    str(err.get("message") or err),
                    retryable=bool(err.get("retryable")),
                ),
                trace_id=trace_id,
            )
        status = out.get("status") or ("needs_hitl" if out.get("needs_hitl") else "ok")
        return success_response(
            {
                "trace_id": out["trace_id"],
                "patient_id": out["patient_id"],
                "validation": out.get("validation"),
                "summary": out.get("summary"),
                "needs_hitl": out.get("needs_hitl"),
                "discharge_blocked": out.get("discharge_blocked"),
                "report_uris": out.get("report_uris"),
                "indexed": out.get("indexed"),
                "indexed_chunks": out.get("indexed_chunks"),
                "gate": out.get("gate"),
                "stages_run": out.get("stages_run"),
                "pipeline_order": out.get("pipeline_order"),
                "status": status,
            },
            trace_id=trace_id,
            status=status if status in {"ok", "needs_hitl"} else "ok",
        )

    # Alias for Gradio / simple clients
    @app.post("/process")
    def process_alias(
        body: ProcessRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        return a2a_process(body, _token)  # type: ignore[arg-type]

    return app


def build_gradio_ui():
    """Minimal Gradio — Process patient button (FA5 Host UI)."""
    import gradio as gr

    from discharge_ai.infra.config import clear_settings_cache, get_settings

    def _run(patient_id: str, use_fixture: bool) -> str:
        clear_settings_cache()
        tid = str(uuid4())
        out = process_patient(
            (patient_id or "").strip().upper(),
            trace_id=tid,
            use_fixture_case=bool(use_fixture),
            deps=PipelineDeps(push_events=_PUSH_INBOX),
        )
        import json

        return json.dumps(
            {
                "status": out.get("status"),
                "trace_id": out.get("trace_id"),
                "needs_hitl": out.get("needs_hitl"),
                "discharge_blocked": out.get("discharge_blocked"),
                "indexed": out.get("indexed"),
                "report_uris": out.get("report_uris"),
                "summary_sections": [
                    s.get("name") for s in (out.get("summary") or {}).get("sections") or []
                ],
                "stages_run": out.get("stages_run"),
                "gate": out.get("gate"),
                "error": out.get("error"),
            },
            indent=2,
        )

    with gr.Blocks(title="Discharge AI Host") as demo:
        gr.Markdown("# Discharge AI — Host Orchestrator\nFrozen pipeline for one `patient_id`.")
        pid = gr.Textbox(label="Patient ID", value="P1019")
        fixture = gr.Checkbox(
            label="Use fixture case after Monitor (lab)",
            value=True,
        )
        btn = gr.Button("Process patient")
        out = gr.Code(label="Result", language="json")
        btn.click(_run, inputs=[pid, fixture], outputs=[out])
        gr.Markdown(
            f"Port **{get_settings().ports.host_orchestrator}** · "
            f"Auth header `X-Agent-Auth-Token`"
        )
    return demo


app = create_app()
