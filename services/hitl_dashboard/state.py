"""Session state + HITL feedback persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from discharge_ai.infra.config import get_settings

PATIENTS = ["P1019", "P1020", "P1021", "P1022", "P1023", "P1024"]

PAGES = (
    "Document Viewer",
    "Validation Report",
    "HITL Corrections",
    "RAG Q&A",
    "Discharge Summary",
)


def ensure_session_defaults() -> None:
    import streamlit as st

    defaults: dict[str, Any] = {
        "patient_id": "P1019",
        "page": PAGES[0],
        "pipeline_result": None,
        "case": None,
        "validation": None,
        "summary": None,
        "trace_id": None,
        "rag_session_id": None,
        "rag_history": [],
        "langfuse_trace_url": "",
        "last_error": None,
        "approval_note": "",
        "risk_override": "Keep model",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def feedback_path() -> Path:
    settings = get_settings()
    root = settings.abs_path(settings.paths.data_hitl)
    root.mkdir(parents=True, exist_ok=True)
    return root / "feedback.jsonl"


def append_feedback(payload: dict[str, Any]) -> Path:
    path = feedback_path()
    row = {
        **payload,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def risk_badge_class(level: str | None) -> str:
    lv = (level or "").lower()
    if lv == "high":
        return "badge-bad"
    if lv == "medium":
        return "badge-warn"
    if lv == "low":
        return "badge-ok"
    return "badge-mute"
