"""Population benchmarks stub data (Secondary MCP Analytics)."""

from __future__ import annotations

from typing import Any

# Minimal FA5-style population benchmarks by ICD-10 family
_BENCHMARKS: dict[str, dict[str, Any]] = {
    "E11": {
        "diagnosis_family": "Type 2 diabetes mellitus",
        "avg_los_days": 3.2,
        "readmission_30d_rate": 0.11,
        "common_meds": ["Metformin", "Sitagliptin", "Insulin glargine"],
        "cohort_size": 1840,
    },
    "I10": {
        "diagnosis_family": "Essential hypertension",
        "avg_los_days": 2.1,
        "readmission_30d_rate": 0.07,
        "common_meds": ["Lisinopril", "Amlodipine", "Hydrochlorothiazide"],
        "cohort_size": 3200,
    },
    "J18": {
        "diagnosis_family": "Pneumonia, organism unspecified",
        "avg_los_days": 4.5,
        "readmission_30d_rate": 0.14,
        "common_meds": ["Amoxicillin", "Azithromycin", "Ceftriaxone"],
        "cohort_size": 960,
    },
    "I50": {
        "diagnosis_family": "Heart failure",
        "avg_los_days": 5.1,
        "readmission_30d_rate": 0.22,
        "common_meds": ["Furosemide", "Carvedilol", "Lisinopril"],
        "cohort_size": 710,
    },
}

_DEFAULT = {
    "diagnosis_family": "General medicine (unspecified)",
    "avg_los_days": 3.0,
    "readmission_30d_rate": 0.10,
    "common_meds": [],
    "cohort_size": 5000,
}


def _family_key(code: str) -> str:
    raw = (code or "").strip().upper()
    if not raw:
        return ""
    # E11.9 → E11
    return raw.split(".", 1)[0][:3] if len(raw) >= 3 else raw


def get_benchmarks(diagnosis_codes: list[str] | None) -> dict[str, Any]:
    codes = [c for c in (diagnosis_codes or []) if c]
    if not codes:
        return {
            "benchmarks": {"_default": dict(_DEFAULT)},
            "matched_codes": [],
            "source": "stub_population_v1",
        }

    matched: dict[str, Any] = {}
    matched_codes: list[str] = []
    for code in codes:
        key = _family_key(code)
        matched_codes.append(code)
        if key in _BENCHMARKS:
            matched[code] = dict(_BENCHMARKS[key])
        else:
            item = dict(_DEFAULT)
            item["requested_code"] = code
            matched[code] = item

    return {
        "benchmarks": matched,
        "matched_codes": matched_codes,
        "source": "stub_population_v1",
    }
