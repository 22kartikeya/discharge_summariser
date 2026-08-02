"""Dual-schema synonym map: FA5 Table 3 names ↔ rules.yaml canonical keys."""

from __future__ import annotations

from typing import Any

# Top-level ClinicalCase field synonyms: alias → canonical YAML key
FIELD_SYNONYMS: dict[str, str] = {
    # FA5 Table 3 / common extractor aliases
    "doctors": "consulting_doctors",
    "adr_allergy_info": "allergies",
    "follow_up_appointments": "follow_up_appointment",
    "discharge_approved": "discharge_ok",
    "discharge_approved_by": "attending_physician",
    "sex": "gender",
    "language": "source_language",
    "dob": "date_of_birth",  # kept as extra; not in mandatory YAML list
    "abnormal_labs": "labs",
    # singular/plural tolerance
    "allergy": "allergies",
    "medication": "medications",
    "diagnosis": "discharge_diagnosis",
}

# Medication row synonyms
MEDICATION_SYNONYMS: dict[str, str] = {
    "name": "medicine_name",
    "medicine": "medicine_name",
    "drug": "medicine_name",
    "drug_name": "medicine_name",
    "qty": "total_quantity",
    "quantity": "total_quantity",
}

# FA5 Table 3 blocking fields (mapped to canonical keys)
# Discharge report blocking: patient_id, patient_name, discharge_diagnosis,
# discharge_approved→discharge_ok, medications
BLOCKING_DISCHARGE_FIELDS: tuple[str, ...] = (
    "patient_id",
    "patient_name",
    "discharge_diagnosis",
    "discharge_ok",
    "medications",
)

# Lab report blocking: patient_id, tests
BLOCKING_LAB_FIELDS: tuple[str, ...] = ("patient_id", "tests")

# Bill blocking: patient_id, total_amount, payment_status
BLOCKING_BILL_FIELDS: tuple[str, ...] = (
    "patient_id",
    "total_amount",
    "payment_status",
)

# Prescription (per med) blocking: medicine_name, strength, frequency, route
BLOCKING_PRESCRIPTION_FIELDS: tuple[str, ...] = (
    "medicine_name",
    "strength",
    "frequency",
    "route",
)

# Soft / non-blocking gaps that may trigger HITL-1 elicitation
# (subset of mandatory YAML fields that are NOT in Table 3 blocking set)
SOFT_ELICIT_CANDIDATES: tuple[str, ...] = (
    "age",
    "gender",
    "address",
    "admission_date",
    "discharge_date",
    "ward",
    "bed_no",
    "attending_physician",
    "consulting_doctors",
    "allergies",
    "follow_up_appointment",
    "discharge_instructions",
)


def canonicalize_keys(payload: dict[str, Any], synonyms: dict[str, str]) -> dict[str, Any]:
    """Rename known alias keys to canonical keys. Does not delete unknowns."""
    out: dict[str, Any] = {}
    for key, value in payload.items():
        canon = synonyms.get(key, key)
        if canon in out and key != canon:
            # Prefer already-canonical value if both present
            continue
        out[canon] = value
    return out
