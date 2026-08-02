"""Phase 18 — Clinical Normalizer Agent deep tests (Sampling path)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from discharge_ai.a2a_common import AUTH_HEADER
from discharge_ai.domain import load_case_json
from discharge_ai.infra.config import clear_settings_cache
from services.agent_normalizer.app import create_app
from services.agent_normalizer.graph import get_normalizer_graph, run_normalizer


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> str:
    value = "normalizer-test-token"
    monkeypatch.setenv("AGENT_AUTH_TOKEN", value)
    clear_settings_cache()
    return value


@pytest.fixture
def client(token: str) -> TestClient:
    return TestClient(create_app())


@pytest.fixture
def p1021(project_root: Path):
    return load_case_json(
        project_root / "tests" / "fixtures" / "P1021_rohan_gupta.json"
    ).model_dump(mode="json")


@pytest.fixture
def p1022(project_root: Path):
    return load_case_json(
        project_root / "tests" / "fixtures" / "P1022_allergy_case.json"
    ).model_dump(mode="json")


@pytest.mark.phase18
def test_port_8102(project_root: Path):
    from discharge_ai.infra.config import build_settings

    assert build_settings(project_root=project_root).ports.agent_normalizer == 8102


@pytest.mark.phase18
def test_agent_card(client: TestClient):
    card = client.get("/.well-known/agent.json").json()
    assert card["name"] == "clinical-normalizer"
    assert card["capabilities"]["streaming"] is False


@pytest.mark.phase18
def test_normalize_requires_auth(client: TestClient, p1021):
    r = client.post("/a2a/normalize", json={"case": p1021})
    assert r.status_code == 401


@pytest.mark.phase18
@pytest.mark.live
def test_normalize_p1021_hindi_via_sampling(p1021):
    """Live Bedrock Sampling through medical_lang_bridge."""
    out = run_normalizer(case=p1021, trace_id="norm-p1021-live")
    assert out.get("error") is None, out
    assert out["sampling_used"] is True
    assert out["abbrev_prompt_loaded"] is True
    assert out["source_language"] == "hi"
    conf = out["translation_confidence"]
    assert conf is not None and 0.0 <= float(conf) <= 1.0
    case = out["case"]
    assert case["patient_id"] == "P1021"
    # Canonical YAML keys after canonicalize
    assert "medications" in case
    assert case["medications"][0].get("medicine_name")


@pytest.mark.phase18
@pytest.mark.live
def test_normalize_p1022_dutch_via_sampling(p1022):
    out = run_normalizer(case=p1022, trace_id="norm-p1022-live")
    assert out.get("error") is None, out
    assert out["sampling_used"] is True
    assert out["source_language"] == "nl"
    assert 0.0 <= float(out["translation_confidence"]) <= 1.0
    assert out["case"]["patient_id"] == "P1022"


@pytest.mark.phase18
@pytest.mark.live
def test_a2a_normalize_p1021(client: TestClient, token: str, p1021):
    r = client.post(
        "/a2a/normalize",
        json={"case": p1021, "trace_id": "a2a-norm-1"},
        headers={AUTH_HEADER: token},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["metadata"]["status"] == "ok"
    data = body["parts"][0]["data"]
    assert data["sampling_used"] is True
    assert data["abbrev_prompt_loaded"] is True
    assert data["case"]["patient_id"] == "P1021"


@pytest.mark.phase18
def test_english_still_loads_abbrev_prompt_and_samples(project_root: Path):
    case = load_case_json(
        project_root / "tests" / "fixtures" / "P1019_reconciled.json"
    ).model_dump(mode="json")
    out = run_normalizer(case=case, trace_id="norm-p1019-en")
    assert out.get("error") is None, out
    assert out["source_language"] == "en"
    assert out["abbrev_prompt_loaded"] is True
    # Abbreviate step still uses Sampling even when translate is skipped
    assert out["sampling_used"] is True
    assert out["translation_confidence"] is not None


@pytest.mark.phase18
def test_memorysaver_trace(project_root: Path):
    case = load_case_json(
        project_root / "tests" / "fixtures" / "P1019_reconciled.json"
    ).model_dump(mode="json")
    tid = "norm-mem-1"
    run_normalizer(case=case, trace_id=tid)
    snap = get_normalizer_graph().get_state({"configurable": {"thread_id": tid}})
    assert snap.values.get("abbrev_prompt")
    assert snap.values.get("case_out")


@pytest.mark.phase18
def test_missing_trace_id_fails(p1021):
    out = run_normalizer(case=p1021, trace_id="")
    assert out["error"]["code"] == "NORMALIZE_FAILED"
