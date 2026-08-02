"""Phase 15 — risk scoring (in-process; secondary MCP analytics removed)."""

from __future__ import annotations

import pytest

from discharge_ai.domain.risk import score_findings
from discharge_ai.domain.risk_matrix import clear_risk_matrix_cache, load_risk_matrix


@pytest.fixture(autouse=True)
def _clear_matrix():
    clear_risk_matrix_cache()
    yield
    clear_risk_matrix_cache()


@pytest.mark.phase15
def test_thresholds_2_and_8():
    matrix = load_risk_matrix()
    assert matrix["low_max"] == 2
    assert matrix["medium_max"] == 8


@pytest.mark.phase15
def test_allergy_only_finding_forces_high():
    result = score_findings(
        [
            {
                "rule_id": "allergy_contradiction_check",
                "weight_key": "allergy_contradiction",
                "weight": 8,
                "severity": "Critical",
            }
        ]
    )
    assert result["score"] == 8
    assert result["level"] == "High"
    assert "allergy_contradiction" in result["hard_guardrails"]


@pytest.mark.phase15
def test_score_bands():
    low = score_findings([{"rule_id": "soft_gap", "weight": 1}])
    assert low["level"] == "Low"

    medium = score_findings(
        [
            {"rule_id": "a", "weight": 3},
            {"rule_id": "b", "weight": 3},
        ]
    )
    assert medium["level"] == "Medium"

    high_by_score = score_findings(
        [
            {"rule_id": "a", "weight": 5},
            {"rule_id": "b", "weight": 5},
        ]
    )
    assert high_by_score["level"] == "High"


@pytest.mark.phase15
def test_pediatric_service_line_hard_guardrail():
    result = score_findings([], service_line="Pediatric Ward")
    assert "service_line_pediatric" in result["hard_guardrails"]
    assert result["level"] == "High"


@pytest.mark.phase15
def test_low_translation_confidence():
    result = score_findings([], translation_confidence=0.4)
    assert result["score"] >= 3
    assert "translation_confidence_below_threshold" in result["hard_guardrails"]
    assert result["level"] == "High"


@pytest.mark.phase15
def test_analytics_mcp_not_in_lab_mesh():
    from discharge_ai.lab.services import LAB_SERVICES

    assert not any(s.name == "mcp_analytics" for s in LAB_SERVICES)
