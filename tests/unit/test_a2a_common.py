"""Phase 06 — A2A common kit deep tests (auth, card, push, errors)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from discharge_ai.a2a_common import (
    AUTH_HEADER,
    PushClient,
    build_agent_card,
    build_push_event,
    error_response,
    make_error,
    verify_agent_token,
)
from discharge_ai.a2a_common.test_app import create_ping_app
from discharge_ai.domain.models import PushEvent


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = "test-secret-token-phase6"
    monkeypatch.setenv("AGENT_AUTH_TOKEN", value)
    return value


@pytest.mark.phase6
def test_verify_rejects_missing_token(token: str):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        verify_agent_token(None)
    assert exc.value.status_code == 401


@pytest.mark.phase6
def test_verify_rejects_wrong_token(token: str):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        verify_agent_token("wrong")
    assert exc.value.status_code == 401


@pytest.mark.phase6
def test_verify_accepts_correct_token(token: str):
    assert verify_agent_token(token) == token


@pytest.mark.phase6
def test_agent_card_streaming_and_push_flags():
    card = build_agent_card(
        name="summary",
        description="Summary agent",
        url="http://127.0.0.1:8104",
        streaming=True,
        push_notifications=True,
    )
    public = card.to_public_dict()
    assert public["capabilities"]["streaming"] is True
    assert public["capabilities"]["pushNotifications"] is True
    assert public["authentication"]["credentials"] == AUTH_HEADER
    assert "skills" in public


@pytest.mark.phase6
def test_ping_app_requires_auth(token: str):
    app = create_ping_app(streaming=True, push_notifications=True)
    client = TestClient(app)

    card = client.get("/.well-known/agent.json")
    assert card.status_code == 200
    body = card.json()
    assert body["capabilities"]["streaming"] is True
    assert body["capabilities"]["pushNotifications"] is True

    denied = client.post("/ping")
    assert denied.status_code == 401

    ok = client.post("/ping", headers={AUTH_HEADER: token})
    assert ok.status_code == 200
    assert ok.json()["metadata"]["status"] == "ok"
    assert ok.json()["parts"][0]["data"]["pong"] is True


@pytest.mark.phase6
def test_push_event_payload_shape():
    event = build_push_event(
        trace_id="t1",
        patient_id="P1019",
        event_type="validation_complete",
        status="ok",
        artifact_uri="data/reports/P1019/audit.json",
    )
    assert isinstance(event, PushEvent)
    payload = event.model_dump(mode="json")
    for key in ("trace_id", "patient_id", "event_type", "status", "artifact_uri"):
        assert key in payload
    assert payload["event_type"] == "validation_complete"
    assert payload["status"] == "ok"


@pytest.mark.phase6
def test_push_client_posts_to_webhook(token: str):
    import json

    import httpx

    received: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"accepted": True})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="http://webhook.local")

    event = build_push_event(
        trace_id="t2",
        patient_id="P1022",
        event_type="validation_complete",
        status="needs_hitl",
        artifact_uri="data/reports/P1022/audit.json",
    )
    result = PushClient("http://webhook.local/push", client=client).send(event)
    assert result["accepted"] is True
    assert len(received) == 1
    assert received[0]["patient_id"] == "P1022"
    assert received[0]["status"] == "needs_hitl"
    assert received[0]["event_type"] == "validation_complete"
    assert "artifact_uri" in received[0]

@pytest.mark.phase6
def test_error_envelope_shape():
    err = make_error("EHR_UNAVAILABLE", "down", retryable=True, fallback="retry_once")
    body = error_response(err, trace_id="abc")
    assert body["metadata"]["status"] == "error"
    assert body["parts"][0]["data"]["error"]["code"] == "EHR_UNAVAILABLE"
    assert body["parts"][0]["data"]["error"]["retryable"] is True
