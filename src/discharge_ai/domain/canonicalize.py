"""Canonicalize raw extracted JSON (FA5 aliases OK) into ClinicalCase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from discharge_ai.domain.models import BillSummary, ClinicalCase, LabResult, Medication
from discharge_ai.domain.synonyms import (
    FIELD_SYNONYMS,
    MEDICATION_SYNONYMS,
    canonicalize_keys,
)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def canonicalize_medication(raw: dict[str, Any]) -> Medication:
    data = canonicalize_keys(raw, MEDICATION_SYNONYMS)
    return Medication.model_validate(data)


def canonicalize_lab(raw: dict[str, Any] | str) -> LabResult:
    if isinstance(raw, str):
        return LabResult(test=raw)
    return LabResult.model_validate(raw)


def canonicalize_case(raw: dict[str, Any]) -> ClinicalCase:
    """Convert extractor/FA5-shaped dict into canonical ClinicalCase."""
    data = canonicalize_keys(dict(raw), FIELD_SYNONYMS)

    meds_raw = _as_list(data.pop("medications", None) or [])
    labs_raw = _as_list(data.pop("labs", None) or [])
    bill_raw = data.pop("bill", None)

    medications = [
        canonicalize_medication(m) if isinstance(m, dict) else Medication(medicine_name=str(m))
        for m in meds_raw
    ]
    labs = [canonicalize_lab(x) for x in labs_raw]

    bill = None
    if isinstance(bill_raw, dict):
        bill = BillSummary.model_validate(bill_raw)

    # Drop unknown extras that aren't on ClinicalCase to avoid validation noise
    known = set(ClinicalCase.model_fields.keys())
    filtered = {k: v for k, v in data.items() if k in known}

    return ClinicalCase(
        **filtered,
        medications=medications,
        labs=labs,
        bill=bill,
    )


def load_case_json(path: Path | str) -> ClinicalCase:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {p}")
    return canonicalize_case(raw)
