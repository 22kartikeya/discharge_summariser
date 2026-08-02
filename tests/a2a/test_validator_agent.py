"""Phase 19 — Clinical Validator Agent deep tests."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from fastmcp.client.elicitation import ElicitResult

from discharge_ai.a2a_common import AUTH_HEADER
from discharge_ai.a2a_common.push import PushClient
from discharge_ai.domain import load_case_json
from discharge_ai.domain.enums import RuleId
from discharge_ai.infra.config import clear_settings_cache
from services.agent_validator.app import create_app
from services.agent_validator.graph import get_validator_graph, run_validator
from services.mock_ehr.app import app as ehr_app, reload_store


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = "validator-test-token"
    monkeypatch.setenv("AGENT_AUTH_TOKEN", value)
    clear_settings_cache()
    return value


@pytest.fixture
def reports_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    clear_settings_cache()
    return tmp_path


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
        if response.status_code == 404:
            from services.mcp_clinical.tools.ehr_validator import EhrUnavailableError

            raise EhrUnavailableError(
                "EHR_PATIENT_NOT_FOUND", f"Patient {patient_id} not found in EHR"
            )
        if response.status_code >= 400:
            from services.mcp_clinical.tools.ehr_validator import EhrUnavailableError

            raise EhrUnavailableError("EHR_UNAVAILABLE", response.text)
        return response.json()

    monkeypatch.setattr(mod, "fetch_ehr_chart", fake_fetch)
    return ehr_client


@pytest.fixture
def push_sink() -> tuple[list[dict], PushClient]:
    received: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"accepted": True})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport, base_url="http://webhook.local")
    return received, PushClient("http://webhook.local/push", client=http)


@pytest.fixture
def p1019(project_root: Path) -> dict:
    # Reconciled case matches EHR; empty allergies=[] is a soft gap, so stamp NKDA.
    case = load_case_json(
        project_root / "tests" / "fixtures" / "P1019_reconciled.json"
    ).model_dump(mode="json")
    case["allergies"] = ["NKDA"]
    return case


@pytest.fixture
def p1021(project_root: Path) -> dict:
    case = load_case_json(
        project_root / "tests" / "fixtures" / "P1021_rohan_gupta.json"
    ).model_dump(mode="json")
    bill_path = project_root / "data" / "input" / "bills" / "P1021_bill.json"
    case["bill"] = json.loads(bill_path.read_text(encoding="utf-8"))
    return case


@pytest.fixture
def p1022(project_root: Path) -> dict:
    return load_case_json(
        project_root / "tests" / "fixtures" / "P1022_allergy_case.json"
    ).model_dump(mode="json")


@pytest.fixture
def client(token: str) -> TestClient:
    return TestClient(create_app())


@pytest.mark.phase19
def test_port_8101(project_root: Path):
    from discharge_ai.infra.config import build_settings

    assert build_settings(project_root=project_root).ports.agent_validator == 8101


@pytest.mark.phase19
def test_agent_card_push_capability(client: TestClient):
    card = client.get("/.well-known/agent.json").json()
    assert card["name"] == "clinical-validator"
    assert card["capabilities"]["streaming"] is False
    assert card["capabilities"]["pushNotifications"] is True


@pytest.mark.phase19
def test_validate_requires_auth(client: TestClient, p1019):
    r = client.post("/a2a/validate", json={"case": p1019})
    assert r.status_code == 401


@pytest.mark.phase19
def test_p1019_low_reports_and_push(
    ehr_ready,
    reports_dir: Path,
    push_sink,
    p1019,
):
    received, push_client = push_sink
    out = run_validator(
        case=p1019,
        trace_id="val-p1019",
        allow_elicit=False,
        push_client=push_client,
    )
    assert out.get("error") is None, out
    assert out["reporter_invoked"] is True
    result = out["result"]
    assert result["patient_id"] == "P1019"
    assert result["discharge_blocked"] is False
    assert result["needs_hitl"] is False
    assert result["risk"]["level"] == "Low"
    assert result["report_uris"]
    assert out["push_status"] == "ok"
    assert out["push_sent"] is True
    assert received and received[0]["event_type"] == "validation_complete"
    assert received[0]["status"] == "ok"
    patient_dir = reports_dir / "P1019"
    assert patient_dir.exists()
    assert list(patient_dir.glob("*.json"))
    assert list(patient_dir.glob("*.html"))
    assert list(patient_dir.glob("*.pdf"))


@pytest.mark.phase19
def test_p1021_needs_hitl(
    ehr_ready,
    reports_dir: Path,
    push_sink,
    p1021,
):
    received, push_client = push_sink
    out = run_validator(
        case=p1021,
        trace_id="val-p1021",
        allow_elicit=False,
        push_client=push_client,
    )
    assert out.get("error") is None, out
    result = out["result"]
    assert result["patient_id"] == "P1021"
    assert result["needs_hitl"] is True
    assert result["missing_soft"]
    rule_ids = {f["rule_id"] for f in result["findings"]}
    assert (
        RuleId.BILL_SETTLEMENT_CHECK.value in rule_ids
        or RuleId.FOLLOW_UP_MISSING_CHECK.value in rule_ids
    )
    assert out["push_status"] in {"needs_hitl", "blocked"}
    assert received[0]["event_type"] == "validation_complete"
    assert out["reporter_invoked"] is True


@pytest.mark.phase19
def test_p1022_allergy_blocked_high(
    ehr_ready,
    reports_dir: Path,
    push_sink,
    p1022,
):
    received, push_client = push_sink
    out = run_validator(
        case=p1022,
        trace_id="val-p1022",
        allow_elicit=False,
        push_client=push_client,
    )
    assert out.get("error") is None, out
    result = out["result"]
    assert result["patient_id"] == "P1022"
    assert result["discharge_blocked"] is True
    assert result["risk"]["level"] == "High"
    allergy = [
        f
        for f in result["findings"]
        if f["rule_id"] == RuleId.ALLERGY_CONTRADICTION_CHECK.value
    ]
    assert allergy
    assert allergy[0]["severity"] == "Critical"
    assert out["push_status"] == "blocked"
    assert received[0]["status"] == "blocked"
    assert out["reporter_invoked"] is True
    assert result["risk"]["score"] >= 8 or result["risk"]["hard_guardrails_triggered"]


@pytest.mark.phase19
def test_elicit_cancel_aborts(ehr_ready, reports_dir: Path, p1021):
    async def cancel_handler(message, response_type, params, context):
        return ElicitResult(action="cancel", content=None)

    out = run_validator(
        case=p1021,
        trace_id="val-elicit-cancel",
        allow_elicit=True,
        elicitation_handler=cancel_handler,
        skip_push=True,
    )
    assert out.get("error")
    assert out["error"]["code"] == "ELICIT_CANCELLED"
    assert out.get("result") is None


@pytest.mark.phase19
def test_ehr_down_failure(reports_dir: Path, p1019, monkeypatch: pytest.MonkeyPatch):
    import services.mcp_clinical.tools.ehr_validator as mod
    from services.mcp_clinical.tools.ehr_validator import EhrUnavailableError

    def boom(patient_id: str, **kwargs):
        raise EhrUnavailableError("EHR_UNAVAILABLE", "connection refused")

    monkeypatch.setattr(mod, "fetch_ehr_chart", boom)
    out = run_validator(
        case=p1019,
        trace_id="val-ehr-down",
        allow_elicit=False,
        skip_push=True,
    )
    assert out.get("error")
    assert out["error"]["code"] == "EHR_UNAVAILABLE"


@pytest.mark.phase19
def test_a2a_validate_p1019(
    client: TestClient,
    token: str,
    ehr_ready,
    reports_dir: Path,
    p1019,
    monkeypatch: pytest.MonkeyPatch,
):
    received: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"accepted": True})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    monkeypatch.setattr(
        "services.agent_validator.graph.PushClient",
        lambda url, **kwargs: PushClient("http://webhook.local/push", client=http),
    )

    r = client.post(
        "/a2a/validate",
        json={"case": p1019, "trace_id": "a2a-val-1019", "allow_elicit": False},
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["metadata"]["status"] == "ok"
    data = body["parts"][0]["data"]
    assert data["validation"]["patient_id"] == "P1019"
    assert data["reporter_invoked"] is True
    assert data["rules_loaded"] is True


@pytest.mark.phase19
def test_memorysaver_checkpoint(ehr_ready, reports_dir: Path, p1019, push_sink):
    _, push_client = push_sink
    tid = "val-memory-1"
    out = run_validator(
        case=p1019,
        trace_id=tid,
        allow_elicit=False,
        push_client=push_client,
    )
    assert out.get("error") is None
    snap = get_validator_graph().get_state({"configurable": {"thread_id": tid}})
    assert snap.values.get("result")
    assert snap.values["result"]["patient_id"] == "P1019"
