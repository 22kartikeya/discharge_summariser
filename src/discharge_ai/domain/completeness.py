"""Completeness helpers — blocking (FA5 Table 3) vs soft (elicit) gaps."""

from __future__ import annotations

from typing import Any

from discharge_ai.domain.models import ClinicalCase, Medication
from discharge_ai.domain.synonyms import (
    BLOCKING_DISCHARGE_FIELDS,
    BLOCKING_PRESCRIPTION_FIELDS,
    SOFT_ELICIT_CANDIDATES,
)


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, (list, dict, tuple)) and len(value) == 0:
        return True
    return False


def missing_blocking_fields(case: ClinicalCase) -> list[str]:
    """FA5 Table 3 discharge blocking fields that are empty."""
    missing: list[str] = []
    data = case.model_dump()
    for field in BLOCKING_DISCHARGE_FIELDS:
        if _is_empty(data.get(field)):
            missing.append(field)
    return missing


def missing_soft_fields(case: ClinicalCase) -> list[str]:
    """Non-blocking mandatory-ish gaps suitable for HITL-1 elicitation."""
    missing: list[str] = []
    data = case.model_dump()
    for field in SOFT_ELICIT_CANDIDATES:
        if _is_empty(data.get(field)):
            missing.append(field)
    return missing


def missing_prescription_blocking(meds: list[Medication]) -> list[dict[str, Any]]:
    """Per-medication blocking gaps (FA5 Table 3 prescription row)."""
    gaps: list[dict[str, Any]] = []
    for idx, med in enumerate(meds):
        data = med.model_dump()
        bad = [f for f in BLOCKING_PRESCRIPTION_FIELDS if _is_empty(data.get(f))]
        if bad:
            gaps.append({"index": idx, "medicine_name": med.medicine_name, "missing": bad})
    return gaps


def discharge_blocked_by_completeness(case: ClinicalCase) -> bool:
    """True if any Table 3 blocking discharge field is missing."""
    return bool(missing_blocking_fields(case)) or bool(
        missing_prescription_blocking(case.medications)
    )
