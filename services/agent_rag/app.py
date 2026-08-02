"""Clinical RAG Agent — A2A streaming server on :8105 (Agno-style five roles)."""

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
from discharge_ai.infra.faiss_store import FaissStore
from services.agent_rag.service import (
    _load_rag_prompt,
    index_case,
    iter_ask_events,
    run_ask,
)


class IndexRequest(BaseModel):
    case: dict[str, Any]
    validation: dict[str, Any] | None = None
    trace_id: str | None = None


class AskRequest(BaseModel):
    patient_id: str
    question: str
    session_id: str | None = None
    trace_id: str | None = None


def create_app(*, store: FaissStore | None = None) -> FastAPI:
    settings = get_settings()
    port = settings.ports.agent_rag
    base_url = f"http://{settings.bind_host}:{port}"
    default_store = store

    app = FastAPI(
        title="Clinical RAG Q&A Agent",
        version="0.1.0",
        description=(
            "Agno-style RAG — Indexing/Retrieval/Augmentation/Generation/Reflection on :8105"
        ),
    )

    card = build_agent_card(
        name="clinical-rag",
        description=(
            "Indexes ClinicalCase into FAISS; streams grounded answers with Triad "
            "faithfulness gate, OOD refusal, and 3-turn session memory."
        ),
        url=base_url,
        streaming=True,
        push_notifications=False,
        skills=[
            AgentSkill(
                id="index",
                name="Index clinical case",
                description="Chunk + embed + FAISS upsert (including blocked cases)",
                tags=["rag", "faiss", "indexing"],
            ),
            AgentSkill(
                id="ask",
                name="Ask grounded question",
                description="Five-role streaming RAG ask",
                tags=["rag", "streaming", "agno"],
            ),
        ],
    )

    def _store() -> FaissStore:
        return default_store or FaissStore()

    @app.get("/.well-known/agent.json")
    def agent_card() -> dict[str, Any]:
        live = get_settings()
        public = card.to_public_dict()
        public["url"] = f"http://{live.bind_host}:{live.ports.agent_rag}"
        public["capabilities"]["streaming"] = True
        return public

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "agent": "clinical-rag",
            "port": get_settings().ports.agent_rag,
            "framework": "agno-style",
            "streaming": True,
            "vector_db": str(get_settings().abs_path(get_settings().paths.data_vector_db)),
        }

    @app.post("/a2a/index")
    def a2a_index(
        body: IndexRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        trace_id = body.trace_id or str(uuid4())
        result = index_case(
            case=body.case, validation=body.validation, store=_store()
        )
        return success_response(result, trace_id=trace_id, status="ok")

    @app.post("/a2a/ask")
    def a2a_ask(
        body: AskRequest,
        _token: str = Depends(require_agent_auth),
    ) -> dict[str, Any]:
        trace_id = body.trace_id or str(uuid4())
        result = run_ask(
            patient_id=body.patient_id,
            question=body.question,
            session_id=body.session_id,
            store=_store(),
        )
        if result.get("error") and not result.get("answer"):
            err = result["error"]
            return error_response(
                make_error(
                    str(err.get("code") or "ASK_FAILED"),
                    str(err.get("message") or err),
                    retryable=bool(err.get("retryable")),
                ),
                trace_id=trace_id,
            )
        status = "ok"
        if result.get("error", {}).get("code") == "HALLUCINATION_BLOCKED":
            status = "blocked"
        return success_response(
            {
                "answer": result.get("answer"),
                "session_id": result.get("session_id"),
                "prompt_loaded": result.get("prompt_loaded"),
                "ood": result.get("ood"),
                "roles_used": result.get("roles_used"),
                "error": result.get("error"),
            },
            trace_id=trace_id,
            status=status,
        )

    @app.post("/a2a/ask/stream")
    async def a2a_ask_stream(
        body: AskRequest,
        _token: str = Depends(require_agent_auth),
    ) -> StreamingResponse:
        trace_id = body.trace_id or str(uuid4())

        async def event_gen():
            try:
                prompt_text = await _load_rag_prompt()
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
            for ev in iter_ask_events(
                patient_id=body.patient_id,
                question=body.question,
                session_id=body.session_id,
                store=_store(),
                prompt_text=prompt_text,
            ):
                ev = {**ev, "trace_id": trace_id}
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
