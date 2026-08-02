"""Phase 04 — domain models, dual schema, risk, completeness (deep tests)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from discharge_ai.domain import (
    RuleId,
    RiskLevel,
    canonicalize_case,
    compute_risk_level,
    discharge_blocked_by_completeness,
    load_case_json,
    missing_blocking_fields,
    missing_prescription_blocking,
    missing_soft_fields,
    needs_hitl_from_risk,
)
from discharge_ai.domain.enums import RULE_META, FindingAction, Severity
from discharge_ai.domain.models import ClinicalCase, Medication
from discharge_ai.domain.synonyms import FIELD_SYNONYMS, canonicalize_keys


@pytest.fixture
def p1021_path(project_root: Path) -> Path:
    fixture = project_root / "tests" / "fixtures" / "P1021_rohan_gupta.json"
    if not fixture.exists():
        fixture = project_root / "data" / "input" / "doctor_reports" / "P1021_rohan_gupta.json"
    assert fixture.exists(), "P1021 fixture missing — run scripts/seed_input.py"
    return fixture


@pytest.mark.phase4
def test_all_fa5_table4_rule_ids_present():
    expected = {
        "med_omission_check",
        "allergy_contradiction_check",
        "diagnosis_mismatch_check",
        "follow_up_missing_check",
        "lab_follow_up_mismatch_check",
        "discharge_approval_check",
        "bill_settlement_check",
    }
    assert {r.value for r in RuleId} == expected
    # Critical blockers from Table 4
    assert RULE_META[RuleId.ALLERGY_CONTRADICTION_CHECK] == (
        Severity.CRITICAL,
        FindingAction.BLOCK,
    )
    assert RULE_META[RuleId.BILL_SETTLEMENT_CHECK][0] == Severity.CRITICAL


@pytest.mark.phase4
def test_synonym_map_covers_fa5_aliases():
    for alias in (
        "doctors",
        "adr_allergy_info",
        "follow_up_appointments",
        "discharge_approved",
    ):
        assert alias in FIELD_SYNONYMS


@pytest.mark.phase4
def test_canonicalize_keys_prefers_canonical_when_both_present():
    raw = {"discharge_ok": True, "discharge_approved": False, "patient_id": "P1"}
    out = canonicalize_keys(raw, FIELD_SYNONYMS)
    assert out["discharge_ok"] is True
    assert "discharge_approved" not in out or out.get("discharge_ok") is True


@pytest.mark.phase4
def test_p1021_canonicalizes_medicine_name_and_yaml_keys(p1021_path: Path):
    case = load_case_json(p1021_path)
    assert case.patient_id == "P1021"
    assert case.patient_name == "Rohan Gupta"
    assert case.discharge_ok is True
    assert case.allergies == ["Penicillin"]
    assert case.source_language == "hi"
    # meds used "name" in raw JSON → medicine_name
    assert len(case.medications) == 3
    assert case.medications[0].medicine_name == "Metformin"
    assert case.medications[0].frequency == "BID"
    assert case.medications[0].route == "ORAL"
    # soft nulls preserved
    assert case.address is None
    assert case.follow_up_appointment is None


@pytest.mark.phase4
def test_p1021_soft_gaps_not_blocking(p1021_path: Path):
    case = load_case_json(p1021_path)
    soft = missing_soft_fields(case)
    assert "address" in soft
    assert "follow_up_appointment" in soft
    # blocking discharge fields are present
    assert missing_blocking_fields(case) == []
    assert discharge_blocked_by_completeness(case) is False
    assert missing_prescription_blocking(case.medications) == []


@pytest.mark.phase4
def test_fa5_aliases_canonicalize_to_yaml_keys():
    raw = {
        "patient_id": "PX",
        "patient_name": "Test",
        "doctors": ["Dr A"],
        "adr_allergy_info": ["Aspirin"],
        "follow_up_appointments": "2026-09-01",
        "discharge_approved": True,
        "discharge_diagnosis": "HTN",
        "medications": [
            {
                "name": "Lisinopril",
                "strength": "10 mg",
                "frequency": "QD",
                "route": "ORAL",
            }
        ],
    }
    case = canonicalize_case(raw)
    assert case.consulting_doctors == ["Dr A"]
    assert case.allergies == ["Aspirin"]
    assert case.follow_up_appointment == "2026-09-01"
    assert case.discharge_ok is True
    assert case.medications[0].medicine_name == "Lisinopril"


@pytest.mark.phase4
def test_blocking_missing_discharge_ok():
    case = ClinicalCase(
        patient_id="P1",
        patient_name="X",
        discharge_diagnosis=["Dx"],
        discharge_ok=None,
        medications=[
            Medication(
                medicine_name="A",
                strength="1mg",
                frequency="QD",
                route="ORAL",
            )
        ],
    )
    assert "discharge_ok" in missing_blocking_fields(case)
    assert discharge_blocked_by_completeness(case) is True


@pytest.mark.phase4
def test_blocking_incomplete_prescription():
    case = ClinicalCase(
        patient_id="P1",
        patient_name="X",
        discharge_diagnosis=["Dx"],
        discharge_ok=True,
        medications=[Medication(medicine_name="A")],  # missing strength/freq/route
    )
    gaps = missing_prescription_blocking(case.medications)
    assert gaps
    assert set(gaps[0]["missing"]) >= {"strength", "frequency", "route"}
    assert discharge_blocked_by_completeness(case) is True


@pytest.mark.phase4
def test_risk_thresholds_2_and_8():
    assert compute_risk_level(0).level == RiskLevel.LOW
    assert compute_risk_level(2).level == RiskLevel.LOW
    assert compute_risk_level(3).level == RiskLevel.MEDIUM
    assert compute_risk_level(8).level == RiskLevel.MEDIUM
    assert compute_risk_level(9).level == RiskLevel.HIGH


@pytest.mark.phase4
def test_hard_guardrail_forces_high_even_low_score():
    risk = compute_risk_level(1, hard_guardrails=["allergy_contradiction"])
    assert risk.level == RiskLevel.HIGH
    assert needs_hitl_from_risk(risk) is True
    assert risk.recommendation_ui.value == "Reject"


@pytest.mark.phase4
def test_low_risk_does_not_need_hitl():
    risk = compute_risk_level(1)
    assert needs_hitl_from_risk(risk) is False
    assert risk.recommendation_ui.value == "Approve"


@pytest.mark.phase4
def test_p1021_fixture_json_roundtrip_shape(p1021_path: Path):
    raw = json.loads(p1021_path.read_text())
    assert "name" in raw["medications"][0]  # pre-canonical alias
    case = canonicalize_case(raw)
    dumped = case.model_dump()
    assert "medicine_name" in dumped["medications"][0]
    assert dumped["medications"][0]["medicine_name"] == "Metformin"
