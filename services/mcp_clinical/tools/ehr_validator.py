"""EHR Validation Tool — cross-check ClinicalCase vs Mock EHR (FA5 Table 4).

Contract:
  Input:  { case }
  Output: { findings: Finding[], chart?, error? }
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import yaml

from discharge_ai.domain.canonicalize import canonicalize_case
from discharge_ai.domain.drug_normalize import (
    canonicalize_drug_name,
    drug_names_match,
    is_penicillin_allergen,
    is_penicillin_class_drug,
)
from discharge_ai.domain.enums import RULE_META, RULE_WEIGHT_KEY, FindingAction, RuleId, Severity
from discharge_ai.domain.models import ClinicalCase, Finding, Medication
from discharge_ai.infra.config import get_settings


def _load_weights() -> dict[str, float]:
    path = get_settings().abs_path(get_settings().paths.rules_yaml)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    weights = (raw.get("risk_scoring_matrix") or {}).get("weights") or {}
    return {str(k): float(v) for k, v in weights.items()}


def _finding(
    rule_id: RuleId,
    message: str,
    *,
    field: str | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    severity, action = RULE_META[rule_id]
    weight_key = RULE_WEIGHT_KEY[rule_id]
    # medication_added uses a different weight key but same RuleId family
    wmap = weights or {}
    weight = wmap.get(weight_key)
    return Finding(
        rule_id=rule_id,
        severity=severity,
        action=action,
        message=message,
        field=field,
        weight_key=weight_key,
        weight=weight,
    ).model_dump(mode="json")


def fetch_ehr_chart(
    patient_id: str,
    *,
    base_url: str | None = None,
    client: httpx.Client | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """GET /patients/{id}/chart from Mock EHR."""
    settings = get_settings()
    url_base = (base_url or settings.urls.ehr_base_url).rstrip("/")
    timeout = timeout if timeout is not None else float(settings.timeouts.ehr_seconds)
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        response = http.get(f"{url_base}/patients/{patient_id}/chart")
        if response.status_code == 404:
            raise EhrUnavailableError(
                "EHR_PATIENT_NOT_FOUND",
                f"Patient {patient_id} not found in EHR",
            )
        if response.status_code >= 400:
            raise EhrUnavailableError(
                "EHR_UNAVAILABLE",
                f"EHR returned HTTP {response.status_code}: {response.text[:200]}",
            )
        return response.json()
    except EhrUnavailableError:
        raise
    except httpx.HTTPError as exc:
        raise EhrUnavailableError("EHR_UNAVAILABLE", f"EHR request failed: {exc}") from exc
    finally:
        if owns_client:
            http.close()


class EhrUnavailableError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def _case_med_names(case: ClinicalCase) -> list[str]:
    names: list[str] = []
    for med in case.medications:
        if med.medicine_name:
            names.append(med.medicine_name)
    return names


def _ehr_med_names(chart: dict[str, Any]) -> list[str]:
    meds = chart.get("medications") or []
    names: list[str] = []
    for med in meds:
        if isinstance(med, dict) and med.get("name"):
            names.append(str(med["name"]))
        elif isinstance(med, str):
            names.append(med)
    return names


def _allergies_list(case: ClinicalCase, chart: dict[str, Any]) -> list[str]:
    allergies: list[str] = []
    if case.allergies:
        if isinstance(case.allergies, list):
            allergies.extend(str(a) for a in case.allergies)
        else:
            allergies.append(str(case.allergies))
    for a in chart.get("allergies") or []:
        allergies.append(str(a))
    return allergies


def _extract_icd_codes(text: str) -> set[str]:
    return {m.group(0).upper() for m in re.finditer(r"\b[A-Z]\d{2}(?:\.\d{1,4})?\b", text or "")}


def check_allergy_contradiction(
    case: ClinicalCase, chart: dict[str, Any], weights: dict[str, float]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    allergies = _allergies_list(case, chart)
    if not any(is_penicillin_allergen(a) for a in allergies):
        return findings

    for med in _case_med_names(case):
        if is_penicillin_class_drug(med):
            findings.append(
                _finding(
                    RuleId.ALLERGY_CONTRADICTION_CHECK,
                    (
                        f"Allergy contradiction: patient allergic to Penicillin-class "
                        f"but discharge includes '{med}' "
                        f"(normalized={canonicalize_drug_name(med)})"
                    ),
                    field="medications",
                    weights=weights,
                )
            )
            break
    return findings


def check_med_omission_and_added(
    case: ClinicalCase, chart: dict[str, Any], weights: dict[str, float]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    case_meds = _case_med_names(case)
    ehr_meds = _ehr_med_names(chart)

    for ehr_med in ehr_meds:
        if not any(drug_names_match(ehr_med, c) for c in case_meds):
            findings.append(
                _finding(
                    RuleId.MED_OMISSION_CHECK,
                    f"Medication omission: EHR lists '{ehr_med}' but discharge case does not",
                    field="medications",
                    weights=weights,
                )
            )

    for case_med in case_meds:
        if not any(drug_names_match(case_med, e) for e in ehr_meds):
            # Unexpected add — still Warning/Flag under med family; weight medication_added
            f = _finding(
                RuleId.MED_OMISSION_CHECK,
                f"Medication added on discharge not present in EHR: '{case_med}'",
                field="medications",
                weights=weights,
            )
            f["weight_key"] = "medication_added"
            f["weight"] = weights.get("medication_added")
            findings.append(f)
    return findings


def check_diagnosis_mismatch(
    case: ClinicalCase, chart: dict[str, Any], weights: dict[str, float]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    patient = chart.get("patient") or {}
    ehr_dx = {str(x).upper() for x in (patient.get("primary_dx") or [])}

    case_codes: set[str] = set()
    dx = case.discharge_diagnosis
    if isinstance(dx, list):
        for item in dx:
            case_codes |= _extract_icd_codes(str(item))
            # bare code
            if re.fullmatch(r"[A-Za-z]\d{2}(?:\.\d{1,4})?", str(item).strip()):
                case_codes.add(str(item).strip().upper())
    elif isinstance(dx, str):
        case_codes |= _extract_icd_codes(dx)

    if ehr_dx and case_codes and ehr_dx.isdisjoint(case_codes):
        findings.append(
            _finding(
                RuleId.DIAGNOSIS_MISMATCH_CHECK,
                f"Diagnosis mismatch: EHR primary_dx={sorted(ehr_dx)} vs case codes={sorted(case_codes)}",
                field="discharge_diagnosis",
                weights=weights,
            )
        )
    elif ehr_dx and not case_codes:
        findings.append(
            _finding(
                RuleId.DIAGNOSIS_MISMATCH_CHECK,
                f"Diagnosis mismatch: case has no ICD codes; EHR primary_dx={sorted(ehr_dx)}",
                field="discharge_diagnosis",
                weights=weights,
            )
        )
    return findings


def check_follow_up_missing(
    case: ClinicalCase, chart: dict[str, Any], weights: dict[str, float]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    plan = chart.get("care_plan") or {}
    if not plan.get("followup_required"):
        return findings
    if case.follow_up_appointment and str(case.follow_up_appointment).strip():
        return findings
    speciality = plan.get("speciality") or "follow-up"
    window = plan.get("window_days")
    msg = f"Follow-up missing: EHR care plan requires {speciality}"
    if window:
        msg += f" within {window} days"
    findings.append(
        _finding(
            RuleId.FOLLOW_UP_MISSING_CHECK,
            msg,
            field="follow_up_appointment",
            weights=weights,
        )
    )
    return findings


def check_lab_follow_up(
    case: ClinicalCase, chart: dict[str, Any], weights: dict[str, float]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    labs = chart.get("labs") or []
    follow = (case.follow_up_appointment or "") + " " + (case.discharge_instructions or "")
    follow_l = follow.lower()

    for lab in labs:
        if not isinstance(lab, dict):
            continue
        if not lab.get("abnormal"):
            continue
        action = str(lab.get("action_in_ehr") or "").strip()
        test = str(lab.get("test") or "lab")
        # If EHR already has an action AND discharge mentions follow-up / recheck / continue — ok
        if action and (
            "recheck" in follow_l
            or "follow" in follow_l
            or test.lower() in follow_l
            or "continue" in follow_l
        ):
            continue
        if action and case.follow_up_appointment:
            continue
        if not action and case.follow_up_appointment:
            continue
        findings.append(
            _finding(
                RuleId.LAB_FOLLOW_UP_MISMATCH_CHECK,
                f"Abnormal lab '{test}' lacks clear discharge follow-up "
                f"(EHR action={action!r})",
                field="labs",
                weights=weights,
            )
        )
    return findings


def check_discharge_approval(
    case: ClinicalCase, weights: dict[str, float]
) -> list[dict[str, Any]]:
    if case.discharge_ok is True:
        return []
    return [
        _finding(
            RuleId.DISCHARGE_APPROVAL_CHECK,
            "Discharge approval missing or false (discharge_ok must be true)",
            field="discharge_ok",
            weights=weights,
        )
    ]


def check_bill_settlement(
    case: ClinicalCase, weights: dict[str, float]
) -> list[dict[str, Any]]:
    bill = case.bill
    if bill is None:
        return []
    status = (bill.payment_status or "").strip().upper()
    unpaid = status in {"UNPAID", "PENDING", "DUE", "OUTSTANDING", "PARTIAL"}
    if unpaid and case.discharge_ok is True:
        return [
            _finding(
                RuleId.BILL_SETTLEMENT_CHECK,
                f"Bill settlement required: payment_status={bill.payment_status!r} "
                "with discharge_ok=true",
                field="bill.payment_status",
                weights=weights,
            )
        ]
    return []


def validate_against_chart(
    case: ClinicalCase | dict[str, Any],
    chart: dict[str, Any],
) -> dict[str, Any]:
    """Run all Table 4 checks against an already-fetched chart."""
    clinical = case if isinstance(case, ClinicalCase) else canonicalize_case(case)
    weights = _load_weights()
    findings: list[dict[str, Any]] = []
    findings.extend(check_allergy_contradiction(clinical, chart, weights))
    findings.extend(check_med_omission_and_added(clinical, chart, weights))
    findings.extend(check_diagnosis_mismatch(clinical, chart, weights))
    findings.extend(check_follow_up_missing(clinical, chart, weights))
    findings.extend(check_lab_follow_up(clinical, chart, weights))
    findings.extend(check_discharge_approval(clinical, weights))
    findings.extend(check_bill_settlement(clinical, weights))

    critical = [f for f in findings if f.get("severity") == Severity.CRITICAL.value]
    return {
        "patient_id": clinical.patient_id,
        "findings": findings,
        "finding_count": len(findings),
        "critical_count": len(critical),
        "has_allergy_contradiction": any(
            f.get("rule_id") == RuleId.ALLERGY_CONTRADICTION_CHECK.value for f in findings
        ),
        "rules_checked": [r.value for r in RuleId],
    }


def run_ehr_validation(
    *,
    case: ClinicalCase | dict[str, Any],
    base_url: str | None = None,
    client: httpx.Client | None = None,
    chart: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fetch chart (unless provided) and validate."""
    clinical = case if isinstance(case, ClinicalCase) else canonicalize_case(case)
    if not clinical.patient_id:
        return {
            "error": {
                "code": "EHR_VALIDATION_FAILED",
                "message": "case.patient_id is required",
            },
            "findings": [],
        }

    try:
        resolved_chart = chart if chart is not None else fetch_ehr_chart(
            clinical.patient_id,
            base_url=base_url,
            client=client,
        )
    except EhrUnavailableError as exc:
        return {
            "error": {"code": exc.code, "message": str(exc)},
            "findings": [],
            "patient_id": clinical.patient_id,
        }

    result = validate_against_chart(clinical, resolved_chart)
    result["chart_summary"] = {
        "allergies": resolved_chart.get("allergies"),
        "medication_names": _ehr_med_names(resolved_chart),
        "primary_dx": (resolved_chart.get("patient") or {}).get("primary_dx"),
        "care_plan": resolved_chart.get("care_plan"),
    }
    return result
