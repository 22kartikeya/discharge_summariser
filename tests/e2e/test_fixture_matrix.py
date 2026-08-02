"""Phase 26 — P1019–P1024 fixture matrix (LLM_MODE=mock, in-process Host)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from discharge_ai.infra.config import clear_settings_cache
from discharge_ai.infra.faiss_store import FaissStore
from services.mock_ehr.app import app as ehr_app, reload_store
from services.orchestrator.app import clear_push_inbox, get_push_inbox
from services.orchestrator.pipeline import (
    PIPELINE_STAGES,
    PipelineDeps,
    load_fixture_case,
    process_patient,
)


@dataclass(frozen=True)
class MatrixExpect:
    patient_id: str
    summary: bool
    needs_hitl: bool
    label: str


# Roadmap oracle: P1019/P1023 auto; P1020 soft auto; P1021 HITL; P1022/P1024 hard HITL
MATRIX: tuple[MatrixExpect, ...] = (
    MatrixExpect("P1019", True, False, "auto_summary"),
    MatrixExpect("P1020", True, False, "soft_auto"),
    MatrixExpect("P1021", False, True, "hitl"),
    MatrixExpect("P1022", False, True, "hard_hitl"),
    MatrixExpect("P1023", True, False, "auto_summary"),
    MatrixExpect("P1024", False, True, "hard_hitl"),
)


@pytest.fixture
def mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "mock")
    monkeypatch.setenv("RAG_EMBED_MODE", "hash")
    clear_settings_cache()


@pytest.fixture
def reports_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    clear_settings_cache()
    return tmp_path / "reports"


@pytest.fixture
def vector_store(tmp_path: Path) -> FaissStore:
    return FaissStore(root=tmp_path / "vector_db", dim=384)


@pytest.fixture
def ehr_ready(project_root: Path, monkeypatch: pytest.MonkeyPatch):
    json_dir = project_root / "services" / "mock_ehr" / "json"
    if not (json_dir / "patients.json").exists():
        import subprocess
        import sys

        subprocess.check_call(
            [sys.executable, str(project_root / "scripts" / "export_ehr_json.py")]
        )
    reload_store()
    ehr_client = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(
        ehr_app
    )
    import services.mcp_clinical.tools.ehr_validator as mod

    def fake_fetch(patient_id: str, **kwargs):
        response = ehr_client.get(f"/patients/{patient_id}/chart")
        if response.status_code >= 400:
            from services.mcp_clinical.tools.ehr_validator import EhrUnavailableError

            raise EhrUnavailableError("EHR_UNAVAILABLE", response.text)
        return response.json()

    monkeypatch.setattr(mod, "fetch_ehr_chart", fake_fetch)
    return ehr_client


@pytest.mark.phase26
def test_fixture_loader_covers_matrix(project_root: Path):
    for row in MATRIX:
        case = load_fixture_case(row.patient_id, project_root)
        assert case["patient_id"] == row.patient_id


@pytest.mark.phase26
@pytest.mark.parametrize("row", MATRIX, ids=[m.patient_id for m in MATRIX])
def test_fixture_matrix_row(
    row: MatrixExpect,
    mock_llm,
    ehr_ready,
    reports_dir: Path,
    vector_store: FaissStore,
):
    clear_push_inbox()
    deps = PipelineDeps(faiss_store=vector_store, push_events=get_push_inbox())
    out = process_patient(
        row.patient_id,
        trace_id=f"matrix-{row.patient_id}",
        deps=deps,
        use_fixture_case=True,
    )
    assert out.get("error") is None, out
    assert out["stages_run"] == list(PIPELINE_STAGES)
    assert out["indexed"] is True
    assert out["report_uris"], f"{row.patient_id} missing report_uris"

    events = {e["event_type"] for e in out["push_events"]}
    assert "validation_complete" in events

    if row.summary:
        assert out["summary"] is not None, f"{row.patient_id} expected summary ({row.label})"
        assert out["needs_hitl"] is False
        assert out["discharge_blocked"] is False
        assert out["gate"]["allow_summary"] is True
        assert out["status"] == "ok"
        assert "summary_complete" in events
        assert [s["name"] for s in out["summary"]["sections"]] == [
            "patient",
            "meds",
            "labs",
            "bill",
            "instructions",
        ]
    else:
        assert out["summary"] is None, f"{row.patient_id} must withhold summary ({row.label})"
        assert out["gate"]["allow_summary"] is False
        assert out["needs_hitl"] is True or out["discharge_blocked"] is True
        assert "summary_complete" not in events
        if row.label == "hard_hitl":
            assert out["discharge_blocked"] is True or (
                out.get("validation") or {}
            ).get("risk", {}).get("level") in {"High", "high"}


@pytest.mark.phase26
def test_matrix_six_of_six_summary(
    mock_llm,
    ehr_ready,
    reports_dir: Path,
    vector_store: FaissStore,
):
    """Aggregate acceptance: exactly the auto patients get summaries."""
    clear_push_inbox()
    got_summary: dict[str, bool] = {}
    for row in MATRIX:
        deps = PipelineDeps(
            faiss_store=FaissStore(
                root=vector_store.root / row.patient_id, dim=384
            ),
            push_events=[],
        )
        out = process_patient(
            row.patient_id,
            trace_id=f"agg-{row.patient_id}",
            deps=deps,
            use_fixture_case=True,
        )
        assert out.get("error") is None, out
        got_summary[row.patient_id] = out["summary"] is not None
    assert got_summary == {m.patient_id: m.summary for m in MATRIX}


@pytest.mark.phase26
def test_p1020_soft_gap_still_auto(
    mock_llm,
    ehr_ready,
    reports_dir: Path,
    vector_store: FaissStore,
):
    deps = PipelineDeps(faiss_store=vector_store, push_events=[])
    out = process_patient(
        "P1020",
        deps=deps,
        use_fixture_case=True,
        trace_id="soft-auto",
    )
    assert out.get("error") is None, out
    validation = out["validation"] or {}
    assert validation.get("missing_soft") or validation.get("elicitation_pending")
    assert (validation.get("risk") or {}).get("level") in {"Low", "low", None} or (
        float((validation.get("risk") or {}).get("score") or 0) <= 2
    )
    assert out["summary"] is not None
    assert out["needs_hitl"] is False
