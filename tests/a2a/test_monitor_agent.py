"""Phase 16 — Discharge Monitor Agent A2A deep tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from discharge_ai.a2a_common import AUTH_HEADER
from discharge_ai.infra.config import clear_settings_cache
from services.agent_monitor.app import create_app
from services.agent_monitor.service import discover_documents


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = "monitor-test-token"
    monkeypatch.setenv("AGENT_AUTH_TOKEN", value)
    clear_settings_cache()
    return value


@pytest.fixture
def client(token: str, project_root: Path) -> TestClient:
    # Ensure seed data for watcher
    if not (project_root / "data/input/doctor_reports/P1022_daan_bakker.png").exists():
        import importlib.util

        path = project_root / "scripts" / "seed_input.py"
        spec = importlib.util.spec_from_file_location("seed_input", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.seed(project_root)
    return TestClient(create_app())


@pytest.mark.phase16
def test_agent_card_non_streaming(client: TestClient):
    r = client.get("/.well-known/agent.json")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "discharge-monitor"
    assert body["capabilities"]["streaming"] is False
    assert body["capabilities"]["pushNotifications"] is False
    assert "8103" in body["url"] or body["url"].endswith(":8103") or "agent_monitor" in body["name"]
    assert any(s["id"] == "discover" for s in body["skills"])
    assert body["authentication"]["credentials"] == AUTH_HEADER


@pytest.mark.phase16
def test_port_from_settings(project_root: Path):
    from discharge_ai.infra.config import build_settings

    s = build_settings(project_root=project_root)
    assert s.ports.agent_monitor == 8103


@pytest.mark.phase16
def test_discover_requires_auth(client: TestClient):
    denied = client.post("/a2a/discover", json={"patient_id": "P1022"})
    assert denied.status_code == 401


@pytest.mark.phase16
def test_discover_p1022_via_mcp_roots(client: TestClient, token: str):
    r = client.post(
        "/a2a/discover",
        json={"patient_id": "P1022", "trace_id": "mon-1"},
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["metadata"]["status"] == "ok"
    assert body["metadata"]["trace_id"] == "mon-1"
    data = body["parts"][0]["data"]
    assert data.get("error") is None
    assert "P1022" in data["patient_ids"] or any(
        "P1022" in f.get("path", "") for f in data["files"]
    )
    paths = {f["path"] for f in data["files"]}
    assert any("P1022_daan_bakker.png" in p for p in paths)
    assert data["root_uri"].startswith("file:")
    assert "data/input" in data["root_uri"]
    # Must go through MCP primary URL config (not raw open)
    assert "mcp_primary_url" in data


@pytest.mark.phase16
def test_discover_all_patients(client: TestClient, token: str):
    r = client.post(
        "/a2a/discover",
        json={"patient_id": None},
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    data = r.json()["parts"][0]["data"]
    assert "P1019" in data["patient_ids"]
    assert "P1022" in data["patient_ids"]


@pytest.mark.phase16
def test_service_discover_documents_direct():
    out = discover_documents(patient_id="P1022")
    assert out.get("error") is None
    assert any("P1022" in f["path"] for f in out["files"])


@pytest.mark.phase16
def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["streaming"] is False
    assert r.json()["port"] == 8103


@pytest.mark.phase16
def test_wrong_token_401(client: TestClient):
    r = client.post(
        "/a2a/discover",
        json={"patient_id": "P1022"},
        headers={AUTH_HEADER: "nope"},
    )
    assert r.status_code == 401
