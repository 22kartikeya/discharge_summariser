"""Phase 23 — HITL Streamlit Dashboard smoke tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from discharge_ai.infra.config import clear_settings_cache
from services.hitl_dashboard import bridge
from services.hitl_dashboard.state import PAGES, PATIENTS, append_feedback
from services.mock_ehr.app import app as ehr_app, reload_store


@pytest.fixture
def ehr_ready(project_root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_EMBED_MODE", "hash")
    clear_settings_cache()
    json_dir = project_root / "services" / "mock_ehr" / "json"
    if not (json_dir / "patients.json").exists():
        import subprocess
        import sys

        subprocess.check_call(
            [sys.executable, str(project_root / "scripts" / "export_ehr_json.py")]
        )
    reload_store()
    ehr_client = TestClient(ehr_app)
    import services.mcp_clinical.tools.ehr_validator as mod

    def fake_fetch(patient_id: str, **kwargs):
        return ehr_client.get(f"/patients/{patient_id}/chart").json()

    monkeypatch.setattr(mod, "fetch_ehr_chart", fake_fetch)
    return ehr_client


@pytest.mark.phase23
def test_port_8501(project_root: Path):
    from discharge_ai.infra.config import build_settings

    assert build_settings(project_root=project_root).ports.hitl_dashboard == 8501


@pytest.mark.phase23
def test_five_pages_present():
    assert len(PAGES) == 5
    assert set(PAGES) == {
        "Document Viewer",
        "Validation Report",
        "HITL Corrections",
        "RAG Q&A",
        "Discharge Summary",
    }


@pytest.mark.phase23
def test_patient_selectors():
    assert "P1019" in PATIENTS and "P1022" in PATIENTS and "P1024" in PATIENTS


@pytest.mark.phase23
def test_app_module_imports():
    import services.hitl_dashboard.app as hitl_app
    import services.hitl_dashboard.styles as styles

    assert callable(hitl_app.main)
    assert "Fraunces" in styles.CUSTOM_CSS
    assert "--sea:" in styles.CUSTOM_CSS
    assert "page-title" in styles.CUSTOM_CSS
    assert "-webkit-text-fill-color" in styles.CUSTOM_CSS
    assert callable(styles.page_header_html)
    html = styles.page_header_html("Document Viewer", "lede")
    assert "page-header" in html and "Document Viewer" in html


@pytest.mark.phase23
def test_feedback_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import services.hitl_dashboard.state as state

    monkeypatch.setattr(state, "feedback_path", lambda: tmp_path / "feedback.jsonl")
    path = append_feedback({"patient_id": "P1021", "action": "test"})
    assert path.exists()
    assert "P1021" in path.read_text(encoding="utf-8")


@pytest.mark.phase23
def test_bridge_pipeline_p1019(ehr_ready, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("RAG_EMBED_MODE", "hash")
    clear_settings_cache()
    from discharge_ai.infra.faiss_store import FaissStore
    import services.hitl_dashboard.bridge as b

    store = FaissStore(root=tmp_path / "v", dim=384)
    monkeypatch.setattr(b, "_vector_store", lambda: store)

    out = bridge.run_host_pipeline("P1019", use_fixture=True)
    assert out.get("error") is None, out
    assert out.get("summary") is not None
    assert out.get("indexed") is True


@pytest.mark.phase23
def test_bridge_corrections_rerun_p1021(ehr_ready, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    clear_settings_cache()
    case = bridge.load_working_case("P1021")
    out = bridge.revalidate_case(
        case,
        elicit_answers={
            "address": "Clinic Road 9",
            "follow_up_appointment": "PCP in 14 days",
        },
    )
    assert out.get("error") is None or out.get("result") is not None


@pytest.mark.phase23
def test_bridge_rag_after_index(ehr_ready, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAG_EMBED_MODE", "hash")
    clear_settings_cache()
    from discharge_ai.infra.faiss_store import FaissStore
    import services.hitl_dashboard.bridge as b

    store = FaissStore(root=tmp_path / "v", dim=384)
    monkeypatch.setattr(b, "_vector_store", lambda: store)
    case = bridge.load_working_case("P1022")
    idx = bridge.ensure_indexed(case, {"discharge_blocked": True})
    assert idx["indexed_chunks"] > 0
    ans = bridge.ask_rag("P1022", "What allergies does the patient have?")
    assert ans.get("error") is None or ans.get("answer")
