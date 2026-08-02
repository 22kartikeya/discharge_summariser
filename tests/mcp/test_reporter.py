"""Phase 14 — Clinical Insight Reporter deep tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastmcp import Client

from discharge_ai.domain import load_case_json
from services.mcp_clinical.server import get_mcp
from services.mcp_clinical.tools.reporter import (
    assemble_audit_payload,
    ensure_under_reports,
    reports_root,
    run_reporter,
)
from services.mcp_clinical.tools.rules_engine import rules_version_sha256
from services.mcp_clinical.tools.reporter import ReporterError


@pytest.fixture
def p1019(project_root: Path):
    return load_case_json(project_root / "tests" / "fixtures" / "P1019_reconciled.json")


@pytest.fixture
def synthetic_partial():
    return {
        "discharge_blocked": False,
        "findings": [
            {
                "rule_id": "med_omission_check",
                "severity": "Warning",
                "action": "Flag",
                "message": "Synthetic omission for report demo",
                "weight": 3,
                "weight_key": "medication_omission",
            }
        ],
    }


@pytest.mark.phase14
def test_rules_version_hash_stable():
    a = rules_version_sha256()
    b = rules_version_sha256()
    assert a == b
    assert len(a) == 64


@pytest.mark.phase14
def test_assemble_payload_stamps_rules_version(p1019, synthetic_partial):
    payload = assemble_audit_payload(
        case=p1019,
        validation_partial=synthetic_partial,
        risk={"score": 3, "level": "Medium", "recommendation_yaml": "Needs Review"},
        trace_id="trace-demo-1",
    )
    assert payload["rules_version"] == rules_version_sha256()
    assert payload["patient_id"] == "P1019"
    assert payload["trace_id"] == "trace-demo-1"
    assert len(payload["findings"]) == 1


@pytest.mark.phase14
def test_write_three_formats(p1019, synthetic_partial, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    from discharge_ai.infra.config import clear_settings_cache

    clear_settings_cache()

    result = run_reporter(
        case=p1019.model_dump(mode="json"),
        validation_partial=synthetic_partial,
        risk={
            "score": 3.0,
            "level": "Medium",
            "recommendation_yaml": "Needs Review for any data entry mistakes — Standard HITL",
            "recommendation_ui": "Edit",
            "hard_guardrails_triggered": [],
        },
        trace_id="trace-p1019-report",
    )
    assert result.get("error") is None, result
    assert result["rules_version"]
    for key in ("json_uri", "html_uri", "pdf_uri"):
        assert result[key] and result[key].startswith("file:")

    paths = result["paths"]
    for p in paths.values():
        assert Path(p).exists()
        assert Path(p).is_relative_to(tmp_path)

    data = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert data["rules_version"] == result["rules_version"]
    assert data["patient_id"] == "P1019"
    assert "Synthetic omission" in data["findings"][0]["message"]

    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "P1019" in html
    assert "Discharge Audit Report" in html
    assert result["rules_version"][:12] in html or result["rules_version"] in html
    assert "med_omission_check" in html

    pdf_bytes = Path(paths["pdf"]).read_bytes()
    assert pdf_bytes[:4] == b"%PDF"
    assert Path(paths["json"]).name == "P1019_audit.json"
    assert Path(paths["html"]).name == "P1019_audit.html"
    assert Path(paths["pdf"]).name == "P1019_audit.pdf"

    clear_settings_cache()


@pytest.mark.phase14
def test_path_traversal_rejected(tmp_path: Path):
    root = tmp_path / "reports"
    root.mkdir()
    with pytest.raises(ReporterError) as exc:
        ensure_under_reports(tmp_path / ".." / "etc" / "passwd", root)
    assert exc.value.code == "PATH_TRAVERSAL"


@pytest.mark.phase14
def test_missing_trace_id_fails(p1019):
    result = run_reporter(case=p1019.model_dump(mode="json"), trace_id="")
    assert result["error"]["code"] == "REPORT_FAILED"


@pytest.mark.phase14
def test_mcp_reporter_tool(p1019, synthetic_partial, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))
    from discharge_ai.infra.config import clear_settings_cache

    clear_settings_cache()
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            tools = await client.list_tools()
            assert "clinical_insight_reporter" in {t.name for t in tools}
            result = await client.call_tool(
                "clinical_insight_reporter",
                {
                    "case": p1019.model_dump(mode="json"),
                    "trace_id": "mcp-trace-14",
                    "validation_partial": synthetic_partial,
                    "risk": {
                        "score": 0,
                        "level": "Low",
                        "recommendation_yaml": "Approve — Auto-release",
                    },
                },
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None, data
            assert data["rules_version"]
            assert (tmp_path / "P1019" / "P1019_audit.json").exists()
            assert (tmp_path / "P1019" / "P1019_audit.pdf").exists()

    asyncio.run(_run())
    clear_settings_cache()


@pytest.mark.phase14
def test_reports_root_default(project_root: Path, monkeypatch):
    monkeypatch.delenv("REPORTS_DIR", raising=False)
    from discharge_ai.infra.config import clear_settings_cache

    clear_settings_cache()
    root = reports_root()
    assert root == (project_root / "data" / "reports").resolve()
    clear_settings_cache()
