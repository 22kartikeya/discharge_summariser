"""Phase 20 — Summary Generator Agent deep tests (streaming + gate)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from discharge_ai.a2a_common import AUTH_HEADER
from discharge_ai.a2a_common.push import PushClient
from discharge_ai.domain import load_case_json
from discharge_ai.infra.config import clear_settings_cache
from services.agent_summary.app import create_app
from services.agent_summary.service import (
    SECTION_ORDER,
    gate_allows_summary,
    run_summary,
)


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = "summary-test-token"
    monkeypatch.setenv("AGENT_AUTH_TOKEN", value)
    clear_settings_cache()
    return value


@pytest.fixture
def client(token: str) -> TestClient:
    return TestClient(create_app())


@pytest.fixture
def p1019(project_root: Path) -> dict:
    case = load_case_json(
        project_root / "tests" / "fixtures" / "P1019_reconciled.json"
    ).model_dump(mode="json")
    case["allergies"] = ["NKDA"]
    return case


@pytest.fixture
def p1022(project_root: Path) -> dict:
    return load_case_json(
        project_root / "tests" / "fixtures" / "P1022_allergy_case.json"
    ).model_dump(mode="json")


@pytest.fixture
def validation_low(p1019) -> dict:
    return {
        "patient_id": p1019["patient_id"],
        "trace_id": "val-low",
        "findings": [],
        "risk": {"score": 0.0, "level": "Low", "hard_guardrails_triggered": []},
        "discharge_blocked": False,
        "needs_hitl": False,
        "report_uris": {},
    }


@pytest.fixture
def validation_blocked(p1022) -> dict:
    return {
        "patient_id": p1022["patient_id"],
        "trace_id": "val-blocked",
        "findings": [
            {
                "rule_id": "allergy_contradiction_check",
                "severity": "Critical",
                "action": "Block",
                "message": "allergy",
            }
        ],
        "risk": {
            "score": 8.0,
            "level": "High",
            "hard_guardrails_triggered": ["allergy_contradiction"],
        },
        "discharge_blocked": True,
        "needs_hitl": True,
        "report_uris": {},
    }


@pytest.fixture
def push_sink() -> tuple[list[dict], PushClient]:
    received: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"accepted": True})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport, base_url="http://webhook.local")
    return received, PushClient("http://webhook.local/push", client=http)


@pytest.mark.phase20
def test_port_8104(project_root: Path):
    from discharge_ai.infra.config import build_settings

    assert build_settings(project_root=project_root).ports.agent_summary == 8104


@pytest.mark.phase20
def test_agent_card_streaming(client: TestClient):
    card = client.get("/.well-known/agent.json").json()
    assert card["name"] == "summary-generator"
    assert card["capabilities"]["streaming"] is True
    assert card["capabilities"]["pushNotifications"] is True


@pytest.mark.phase20
def test_summarize_requires_auth(client: TestClient, p1019, validation_low):
    r = client.post(
        "/a2a/summarize",
        json={"case": p1019, "validation": validation_low},
    )
    assert r.status_code == 401


@pytest.mark.phase20
def test_gate_helper(validation_low, validation_blocked):
    ok, _ = gate_allows_summary(validation_low)
    assert ok is True
    bad, reason = gate_allows_summary(validation_blocked)
    assert bad is False
    assert "blocked" in reason or "hitl" in reason or "High" in reason


@pytest.mark.phase20
def test_stream_order_p1019(p1019, validation_low, push_sink):
    received, push_client = push_sink
    out = run_summary(
        case=p1019,
        validation=validation_low,
        trace_id="sum-p1019",
        push_client=push_client,
    )
    assert out.get("error") is None, out
    assert out["section_order"] == list(SECTION_ORDER)
    assert out["prompt_loaded"] is True
    summary = out["summary"]
    assert summary["patient_id"] == "P1019"
    assert [s["name"] for s in summary["sections"]] == list(SECTION_ORDER)
    assert all(s["markdown"] for s in summary["sections"])
    starts = [e["section"] for e in out["events"] if e["event"] == "section_start"]
    assert starts == list(SECTION_ORDER)
    assert out["push_sent"] is True
    assert received and received[0]["event_type"] == "summary_complete"
    assert received[0]["status"] == "ok"


@pytest.mark.phase20
def test_blocked_refused(p1022, validation_blocked):
    out = run_summary(
        case=p1022,
        validation=validation_blocked,
        trace_id="sum-p1022-blocked",
        skip_push=True,
    )
    assert out.get("error")
    assert out["error"]["code"] == "SUMMARY_REFUSED_BLOCKED"


@pytest.mark.phase20
def test_a2a_stream_ndjson(
    client: TestClient,
    token: str,
    p1019,
    validation_low,
    monkeypatch: pytest.MonkeyPatch,
):
    received: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"accepted": True})

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    monkeypatch.setattr(
        "services.agent_summary.service.PushClient",
        lambda url, **kwargs: PushClient("http://webhook.local/push", client=http),
    )

    with client.stream(
        "POST",
        "/a2a/summarize/stream",
        json={"case": p1019, "validation": validation_low, "trace_id": "a2a-sum-1"},
        headers={AUTH_HEADER: token},
    ) as response:
        assert response.status_code == 200
        assert "ndjson" in response.headers.get("content-type", "")
        lines = [ln for ln in response.iter_lines() if ln.strip()]

    events = [json.loads(ln) for ln in lines]
    kinds = [e["event"] for e in events]
    assert "section_start" in kinds
    assert "section_delta" in kinds
    assert "section_end" in kinds
    assert "final" in kinds
    starts = [e["section"] for e in events if e["event"] == "section_start"]
    assert starts == list(SECTION_ORDER)
    final = next(e for e in events if e["event"] == "final")
    assert final["summary"]["patient_id"] == "P1019"
    assert final["prompt_loaded"] is True


@pytest.mark.phase20
def test_a2a_stream_refuses_blocked(
    client: TestClient, token: str, p1022, validation_blocked
):
    with client.stream(
        "POST",
        "/a2a/summarize/stream",
        json={"case": p1022, "validation": validation_blocked},
        headers={AUTH_HEADER: token},
    ) as response:
        assert response.status_code == 200
        lines = [ln for ln in response.iter_lines() if ln.strip()]
    events = [json.loads(ln) for ln in lines]
    assert events[0]["event"] == "error"
    assert events[0]["error"]["code"] == "SUMMARY_REFUSED_BLOCKED"


@pytest.mark.phase20
def test_a2a_summarize_collect(
    client: TestClient,
    token: str,
    p1019,
    validation_low,
    monkeypatch: pytest.MonkeyPatch,
):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"accepted": True})
    )
    http = httpx.Client(transport=transport)
    monkeypatch.setattr(
        "services.agent_summary.service.PushClient",
        lambda url, **kwargs: PushClient("http://webhook.local/push", client=http),
    )
    r = client.post(
        "/a2a/summarize",
        json={"case": p1019, "validation": validation_low, "trace_id": "collect-1"},
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["metadata"]["status"] == "ok"
    data = body["parts"][0]["data"]
    assert data["section_order"] == list(SECTION_ORDER)
    assert data["summary"]["patient_id"] == "P1019"
