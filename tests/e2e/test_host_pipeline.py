"""Phase 22 — Host Orchestrator E2E pipeline tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from discharge_ai.a2a_common import AUTH_HEADER
from discharge_ai.infra.config import clear_settings_cache
from discharge_ai.infra.faiss_store import FaissStore
from services.mock_ehr.app import app as ehr_app, reload_store
from services.orchestrator.app import clear_push_inbox, create_app, get_push_inbox
from services.orchestrator.pipeline import (
    PIPELINE_STAGES,
    PipelineDeps,
    agent_base_urls,
    load_fixture_case,
    process_patient,
)


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = "host-test-token"
    monkeypatch.setenv("AGENT_AUTH_TOKEN", value)
    monkeypatch.setenv("RAG_EMBED_MODE", "hash")
    clear_settings_cache()
    return value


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
    ehr_client = TestClient(ehr_app)
    import services.mcp_clinical.tools.ehr_validator as mod

    def fake_fetch(patient_id: str, **kwargs):
        response = ehr_client.get(f"/patients/{patient_id}/chart")
        if response.status_code >= 400:
            from services.mcp_clinical.tools.ehr_validator import EhrUnavailableError

            raise EhrUnavailableError("EHR_UNAVAILABLE", response.text)
        return response.json()

    monkeypatch.setattr(mod, "fetch_ehr_chart", fake_fetch)
    return ehr_client


@pytest.fixture
def client(token: str, vector_store: FaissStore) -> TestClient:
    clear_push_inbox()
    deps = PipelineDeps(faiss_store=vector_store, push_events=get_push_inbox())
    return TestClient(create_app(deps=deps))


@pytest.mark.phase22
def test_port_8083(project_root: Path):
    from discharge_ai.infra.config import build_settings

    assert build_settings(project_root=project_root).ports.host_orchestrator == 8083


@pytest.mark.phase22
def test_agent_urls_from_settings():
    urls = agent_base_urls()
    assert urls["validator"].endswith(":8101")
    assert urls["rag"].endswith(":8105")
    assert urls["host"].endswith(":8083")
    assert "mcp_primary" in urls


@pytest.mark.phase22
def test_pipeline_order_constant():
    assert PIPELINE_STAGES[0] == "monitor"
    assert PIPELINE_STAGES.index("index") < PIPELINE_STAGES.index("gate")
    assert PIPELINE_STAGES.index("validate") < PIPELINE_STAGES.index("index")


@pytest.mark.phase22
def test_process_requires_auth(client: TestClient):
    r = client.post("/a2a/process", json={"patient_id": "P1019"})
    assert r.status_code == 401


@pytest.mark.phase22
def test_p1019_summary_branch(
    ehr_ready,
    reports_dir: Path,
    vector_store: FaissStore,
):
    clear_push_inbox()
    deps = PipelineDeps(faiss_store=vector_store, push_events=get_push_inbox())
    out = process_patient(
        "P1019",
        trace_id="host-p1019",
        deps=deps,
        use_fixture_case=True,
    )
    assert out.get("error") is None, out
    assert out["stages_run"] == list(PIPELINE_STAGES)
    assert out["stages_run"].index("index") < out["stages_run"].index("gate")
    assert out["indexed"] is True
    assert out["needs_hitl"] is False
    assert out["discharge_blocked"] is False
    assert out["summary"] is not None
    assert [s["name"] for s in out["summary"]["sections"]] == [
        "patient",
        "meds",
        "labs",
        "bill",
        "instructions",
    ]
    assert out["report_uris"]
    assert out["status"] == "ok"
    events = {e["event_type"] for e in out["push_events"]}
    assert "validation_complete" in events
    assert "summary_complete" in events


@pytest.mark.phase22
def test_p1022_needs_hitl_no_summary(
    ehr_ready,
    reports_dir: Path,
    vector_store: FaissStore,
):
    clear_push_inbox()
    deps = PipelineDeps(faiss_store=vector_store, push_events=get_push_inbox())
    out = process_patient(
        "P1022",
        trace_id="host-p1022",
        deps=deps,
        use_fixture_case=True,
    )
    assert out.get("error") is None, out
    assert out["indexed"] is True
    assert out["needs_hitl"] is True or out["discharge_blocked"] is True
    assert out["summary"] is None
    assert out["gate"]["allow_summary"] is False
    assert "summary_or_hitl" in out["stages_run"]
    assert out["stages_run"].index("index") < out["stages_run"].index("gate")
    types = [e["event_type"] for e in out["push_events"]]
    assert "validation_complete" in types
    assert "summary_complete" not in types


@pytest.mark.phase22
def test_monitor_discovers_files_before_fixture(
    ehr_ready, reports_dir: Path, vector_store: FaissStore
):
    deps = PipelineDeps(faiss_store=vector_store)
    out = process_patient(
        "P1019",
        deps=deps,
        use_fixture_case=True,
        trace_id="host-monitor",
    )
    assert out["monitor"]["file_count"] > 0
    assert out["files"]


@pytest.mark.phase22
def test_a2a_process_p1019(
    client: TestClient,
    token: str,
    ehr_ready,
    reports_dir: Path,
):
    r = client.post(
        "/a2a/process",
        json={
            "patient_id": "P1019",
            "trace_id": "a2a-host-1",
            "use_fixture_case": True,
        },
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    data = r.json()["parts"][0]["data"]
    assert data["indexed"] is True
    assert data["summary"] is not None
    assert data["stages_run"] == list(PIPELINE_STAGES)


@pytest.mark.phase22
def test_a2a_process_p1022_hitl(
    client: TestClient,
    token: str,
    ehr_ready,
    reports_dir: Path,
):
    r = client.post(
        "/a2a/process",
        json={"patient_id": "P1022", "use_fixture_case": True},
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    data = r.json()["parts"][0]["data"]
    assert data["summary"] is None
    assert data["needs_hitl"] is True or data["discharge_blocked"] is True
    assert data["indexed"] is True


@pytest.mark.phase22
def test_push_webhook_inbox(client: TestClient):
    clear_push_inbox()
    r = client.post(
        "/push",
        json={
            "trace_id": "t",
            "patient_id": "P1019",
            "event_type": "validation_complete",
            "status": "ok",
        },
    )
    assert r.status_code == 200
    assert r.json()["accepted"] is True
    assert get_push_inbox()[0]["event_type"] == "validation_complete"


@pytest.mark.phase22
def test_fixture_loader_p1019(project_root: Path):
    case = load_fixture_case("P1019", project_root)
    assert case["patient_id"] == "P1019"
    assert case["allergies"]
