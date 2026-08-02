"""Phase 17 — Clinical Extractor Agent (LangGraph) deep tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from discharge_ai.a2a_common import AUTH_HEADER
from discharge_ai.infra.config import clear_settings_cache
from services.agent_extractor.app import create_app
from services.agent_extractor.graph import get_extractor_graph, run_extractor
from services.agent_extractor.parsers import parse_labeled_discharge, try_parse_json_case
from services.agent_monitor.service import discover_documents


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = "extractor-test-token"
    monkeypatch.setenv("AGENT_AUTH_TOKEN", value)
    clear_settings_cache()
    return value


@pytest.fixture
def seed(project_root: Path):
    if not (project_root / "data/input/doctor_reports/P1019_thomas_wright.txt").exists():
        import importlib.util

        path = project_root / "scripts" / "seed_input.py"
        spec = importlib.util.spec_from_file_location("seed_input", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.seed(project_root)


@pytest.fixture
def client(token: str, seed) -> TestClient:
    return TestClient(create_app())


@pytest.mark.phase17
def test_parse_p1019_labeled(project_root: Path, seed):
    text = (
        project_root / "data/input/doctor_reports/P1019_thomas_wright.txt"
    ).read_text(encoding="utf-8")
    parsed = parse_labeled_discharge(text)
    assert parsed["patient_id"] == "P1019"
    assert parsed["patient_name"] == "Thomas Wright"
    assert len(parsed["medications"]) >= 3


@pytest.mark.phase17
def test_parse_p1021_json(project_root: Path, seed):
    text = (
        project_root / "data/input/doctor_reports/P1021_rohan_gupta.json"
    ).read_text(encoding="utf-8")
    parsed = try_parse_json_case(text)
    assert parsed is not None
    assert parsed["patient_id"] == "P1021"


@pytest.mark.phase17
def test_graph_extract_p1019(seed):
    files = discover_documents(patient_id="P1019")["files"]
    # Prefer discharge txt only for speed/clarity
    files = [f for f in files if f["path"].endswith(".txt") and "doctor" in f["path"]]
    assert files
    out = run_extractor(patient_id="P1019", files=files, trace_id="ext-p1019-a")
    assert out.get("error") is None, out
    assert out["prompt_loaded"] is True
    case = out["case"]
    assert case["patient_id"] == "P1019"
    assert case["medications"]
    assert case["medications"][0].get("medicine_name") or case["medications"][0].get(
        "name"
    )


@pytest.mark.phase17
def test_graph_extract_p1021(seed):
    files = discover_documents(patient_id="P1021")["files"]
    files = [f for f in files if f["path"].endswith(".json") and "doctor" in f["path"]]
    out = run_extractor(patient_id="P1021", files=files, trace_id="ext-p1021-a")
    assert out.get("error") is None, out
    case = out["case"]
    assert case["patient_id"] == "P1021"
    assert len(case["medications"]) >= 2
    assert case.get("address") is None or case.get("follow_up_appointment") is None


@pytest.mark.phase17
def test_memorysaver_keyed_by_trace_id(seed):
    files = discover_documents(patient_id="P1019")["files"]
    files = [f for f in files if str(f["path"]).endswith("P1019_thomas_wright.txt")]
    tid = "ext-memory-1"
    run_extractor(patient_id="P1019", files=files, trace_id=tid)
    graph = get_extractor_graph()
    snap = graph.get_state({"configurable": {"thread_id": tid}})
    assert snap.values.get("patient_id") == "P1019"
    assert snap.values.get("case")
    assert snap.values.get("prompt")


@pytest.mark.phase17
def test_a2a_extract_requires_auth(client: TestClient):
    r = client.post("/a2a/extract", json={"patient_id": "P1019"})
    assert r.status_code == 401


@pytest.mark.phase17
def test_a2a_extract_p1019(client: TestClient, token: str, seed):
    files = discover_documents(patient_id="P1019")["files"]
    files = [f for f in files if str(f["path"]).endswith("P1019_thomas_wright.txt")]
    r = client.post(
        "/a2a/extract",
        json={"patient_id": "P1019", "files": files, "trace_id": "a2a-ext-1"},
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["metadata"]["status"] == "ok"
    data = body["parts"][0]["data"]
    assert data["prompt_loaded"] is True
    assert data["case"]["patient_id"] == "P1019"
    assert data["case"]["medications"]


@pytest.mark.phase17
def test_agent_card_and_port(client: TestClient, project_root: Path):
    from discharge_ai.infra.config import build_settings

    card = client.get("/.well-known/agent.json").json()
    assert card["name"] == "clinical-extractor"
    assert card["capabilities"]["streaming"] is False
    assert build_settings(project_root=project_root).ports.agent_extractor == 8100


@pytest.mark.phase17
def test_unsupported_format_warning(seed, tmp_path: Path, monkeypatch):
    # Point reports aside; use a weird file under input via synthetic DocumentRef
    # that harvester rejects — expect HARVEST_FAILED / warnings path
    files = [
        {
            "path": "doctor_reports/no_such_file.xyz",
            "doc_type": "discharge",
            "mime": "application/octet-stream",
            "ocr_used": False,
        }
    ]
    out = run_extractor(patient_id="P1019", files=files, trace_id="ext-bad-fmt")
    assert out.get("error") is not None
    assert out["error"]["code"] in {"HARVEST_FAILED", "EXTRACT_FAILED", "UNSUPPORTED_FORMAT"}
