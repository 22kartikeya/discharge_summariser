"""Bridge HITL UI → Host / Validator / RAG / Summary (no duplicated business rules)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from discharge_ai.infra.config import get_settings
from discharge_ai.infra.faiss_store import FaissStore
from services.agent_monitor.service import discover_documents
from services.agent_rag.service import index_case, run_ask
from services.agent_summary.service import gate_allows_summary, run_summary
from services.agent_validator.graph import run_validator
from services.orchestrator.pipeline import PipelineDeps, load_fixture_case, process_patient


def _vector_store() -> FaissStore:
    settings = get_settings()
    return FaissStore(root=settings.abs_path(settings.paths.data_vector_db))


def list_patient_documents(patient_id: str) -> dict[str, Any]:
    return discover_documents(patient_id=patient_id)


def read_doc_preview(rel_or_abs: str, limit: int = 6000) -> str:
    settings = get_settings()
    root = settings.abs_path(settings.paths.data_input)
    path = Path(rel_or_abs)
    if not path.is_absolute():
        path = root / rel_or_abs
    try:
        path.relative_to(root)
    except ValueError:
        return "[path outside roots — blocked]"
    if not path.exists():
        return "[file missing]"
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
        sidecar = Path(str(path) + ".ocr.txt")
        if sidecar.exists():
            return sidecar.read_text(encoding="utf-8", errors="replace")[:limit]
        return f"[{path.suffix} binary — open OCR sidecar if available]"
    return path.read_text(encoding="utf-8", errors="replace")[:limit]


def run_host_pipeline(patient_id: str, *, use_fixture: bool = True) -> dict[str, Any]:
    deps = PipelineDeps(faiss_store=_vector_store())
    return process_patient(
        patient_id,
        trace_id=str(uuid4()),
        deps=deps,
        use_fixture_case=use_fixture,
        allow_elicit=False,
    )


def load_working_case(patient_id: str) -> dict[str, Any]:
    try:
        return load_fixture_case(patient_id)
    except FileNotFoundError:
        return {"patient_id": patient_id, "medications": [], "allergies": []}


def revalidate_case(
    case: dict[str, Any],
    *,
    elicit_answers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    handler = None
    if elicit_answers is not None:

        async def _accept(message, response_type, params, context):  # noqa: ANN001
            return elicit_answers

        handler = _accept

    return run_validator(
        case=case,
        trace_id=str(uuid4()),
        allow_elicit=bool(handler),
        elicitation_handler=handler,
        skip_push=True,
    )


def ensure_indexed(case: dict[str, Any], validation: dict[str, Any] | None) -> dict[str, Any]:
    return index_case(case=case, validation=validation, store=_vector_store())


def ask_rag(
    patient_id: str,
    question: str,
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    return run_ask(
        patient_id=patient_id,
        question=question,
        session_id=session_id or str(uuid4()),
        store=_vector_store(),
    )


def maybe_summarize(case: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    allowed, reason = gate_allows_summary(validation)
    if not allowed:
        return {
            "error": {
                "code": "SUMMARY_REFUSED_BLOCKED",
                "message": reason,
            }
        }
    return run_summary(
        case=case,
        validation=validation,
        trace_id=str(uuid4()),
        skip_push=True,
    )
