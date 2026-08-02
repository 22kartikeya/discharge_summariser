"""Phase 13 — EHR Validation Tool deep tests (FA5 Table 4)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from fastmcp import Client

from discharge_ai.domain import load_case_json
from discharge_ai.domain.drug_normalize import (
    canonicalize_drug_name,
    is_penicillin_allergen,
    is_penicillin_class_drug,
)
from discharge_ai.domain.enums import RuleId, Severity
from services.mcp_clinical.server import get_mcp
from services.mcp_clinical.tools.ehr_validator import (
    fetch_ehr_chart,
    run_ehr_validation,
    validate_against_chart,
)
from services.mock_ehr.app import app, reload_store


@pytest.fixture
def ehr_client(project_root: Path) -> TestClient:
    json_dir = project_root / "services" / "mock_ehr" / "json"
    if not (json_dir / "patients.json").exists():
        import subprocess
        import sys

        subprocess.check_call(
            [sys.executable, str(project_root / "scripts" / "export_ehr_json.py")]
        )
    reload_store()
    return TestClient(app)


@pytest.fixture
def p1022_case(project_root: Path):
    return load_case_json(project_root / "tests" / "fixtures" / "P1022_allergy_case.json")


@pytest.fixture
def p1019_case(project_root: Path):
    return load_case_json(project_root / "tests" / "fixtures" / "P1019_reconciled.json")


@pytest.fixture
def p1021_case(project_root: Path):
    return load_case_json(project_root / "tests" / "fixtures" / "P1021_rohan_gupta.json")


@pytest.mark.phase13
def test_drug_normalize_amoxicilline_variants():
    assert canonicalize_drug_name("Amoxicilline") == "amoxicillin"
    assert canonicalize_drug_name("Amoxicillin 500 mg") == "amoxicillin"
    assert canonicalize_drug_name("Penicilline") == "penicillin"
    assert is_penicillin_allergen("Penicilline")
    assert is_penicillin_allergen("Penicillin")
    assert is_penicillin_class_drug("Amoxicilline")
    assert is_penicillin_class_drug("Amoxicillin")


@pytest.mark.phase13
def test_p1022_allergy_contradiction_critical(ehr_client: TestClient, p1022_case):
    chart = ehr_client.get("/patients/P1022/chart").json()
    assert "Penicillin" in chart["allergies"]
    result = validate_against_chart(p1022_case, chart)
    assert result["has_allergy_contradiction"] is True
    allergy = [
        f
        for f in result["findings"]
        if f["rule_id"] == RuleId.ALLERGY_CONTRADICTION_CHECK.value
    ]
    assert len(allergy) == 1
    assert allergy[0]["severity"] == Severity.CRITICAL.value
    assert allergy[0]["action"] == "Block"
    assert "amoxicillin" in allergy[0]["message"].lower() or "Amoxicill" in allergy[0]["message"]


@pytest.mark.phase13
def test_p1019_reconciled_low_findings(ehr_client: TestClient, p1019_case):
    chart = ehr_client.get("/patients/P1019/chart").json()
    result = validate_against_chart(p1019_case, chart)
    assert result["has_allergy_contradiction"] is False
    assert result["critical_count"] == 0
    # May still have zero or minor warnings — no critical blockers
    critical = [f for f in result["findings"] if f["severity"] == "Critical"]
    assert critical == []


@pytest.mark.phase13
def test_p1021_follow_up_missing(ehr_client: TestClient, p1021_case):
    chart = ehr_client.get("/patients/P1021/chart").json()
    result = validate_against_chart(p1021_case, chart)
    follow = [
        f
        for f in result["findings"]
        if f["rule_id"] == RuleId.FOLLOW_UP_MISSING_CHECK.value
    ]
    assert follow
    assert follow[0]["severity"] == Severity.CRITICAL.value


@pytest.mark.phase13
def test_bill_unpaid_with_discharge_ok(ehr_client: TestClient, p1019_case):
    case = p1019_case.model_copy(deep=True)
    from discharge_ai.domain.models import BillSummary

    case.bill = BillSummary(bill_id="X", payment_status="UNPAID", total_amount=100)
    chart = ehr_client.get("/patients/P1019/chart").json()
    result = validate_against_chart(case, chart)
    bills = [
        f for f in result["findings"] if f["rule_id"] == RuleId.BILL_SETTLEMENT_CHECK.value
    ]
    assert bills
    assert bills[0]["severity"] == Severity.CRITICAL.value


@pytest.mark.phase13
def test_discharge_approval_check(ehr_client: TestClient, p1019_case):
    case = p1019_case.model_copy(deep=True)
    case.discharge_ok = False
    chart = ehr_client.get("/patients/P1019/chart").json()
    result = validate_against_chart(case, chart)
    approval = [
        f
        for f in result["findings"]
        if f["rule_id"] == RuleId.DISCHARGE_APPROVAL_CHECK.value
    ]
    assert approval


@pytest.mark.phase13
def test_fetch_uses_ehr_base_url_env(ehr_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    # Drive httpx through Starlette TestClient via a tiny adapter
    class Adapter:
        def get(self, url: str, **kwargs):
            path = url.split("http://test", 1)[-1] if "http://test" in url else url
            # fetch_ehr_chart builds f"{base}/patients/..."
            from urllib.parse import urlparse

            parsed = urlparse(url)
            path = parsed.path
            return ehr_client.get(path)

        def close(self):
            return None

    monkeypatch.setenv("EHR_BASE_URL", "http://test")
    from discharge_ai.infra.config import clear_settings_cache

    clear_settings_cache()

    chart = fetch_ehr_chart("P1022", base_url="http://test", client=Adapter())  # type: ignore[arg-type]
    assert chart["patient"]["patient_id"] == "P1022"
    clear_settings_cache()


@pytest.mark.phase13
def test_ehr_unavailable_bad_url():
    result = run_ehr_validation(
        case={"patient_id": "P1022", "patient_name": "X", "discharge_ok": True},
        base_url="http://127.0.0.1:1",
    )
    assert result["error"]["code"] == "EHR_UNAVAILABLE"
    assert result["findings"] == []


@pytest.mark.phase13
def test_run_ehr_validation_with_injected_chart(p1022_case, ehr_client: TestClient):
    chart = ehr_client.get("/patients/P1022/chart").json()
    result = run_ehr_validation(case=p1022_case, chart=chart)
    assert result.get("error") is None
    assert result["has_allergy_contradiction"] is True


@pytest.mark.phase13
def test_mcp_ehr_validation_tool(p1022_case, ehr_client: TestClient, monkeypatch):
    """MCP tool uses EHR_BASE_URL — point fetch at in-process app via chart inject path.

    We patch fetch at tool level by validating through Client with monkeypatched
    run_ehr_validation using chart from TestClient.
    """
    chart = ehr_client.get("/patients/P1022/chart").json()

    # Patch httpx.Client.get used inside fetch — simpler: monkeypatch run path
    import services.mcp_clinical.tools.ehr_validator as mod

    original = mod.fetch_ehr_chart

    def fake_fetch(patient_id, **kwargs):
        assert patient_id == "P1022"
        return chart

    monkeypatch.setattr(mod, "fetch_ehr_chart", fake_fetch)

    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            tools = await client.list_tools()
            assert "ehr_validation_tool" in {t.name for t in tools}
            result = await client.call_tool(
                "ehr_validation_tool",
                {"case": p1022_case.model_dump(mode="json")},
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None
            assert data["has_allergy_contradiction"] is True

    asyncio.run(_run())
    monkeypatch.setattr(mod, "fetch_ehr_chart", original)


@pytest.mark.phase13
def test_diagnosis_mismatch(ehr_client: TestClient, p1019_case):
    case = p1019_case.model_copy(deep=True)
    case.discharge_diagnosis = ["Asthma (J45.909)"]
    chart = ehr_client.get("/patients/P1019/chart").json()
    result = validate_against_chart(case, chart)
    dx = [
        f
        for f in result["findings"]
        if f["rule_id"] == RuleId.DIAGNOSIS_MISMATCH_CHECK.value
    ]
    assert dx
