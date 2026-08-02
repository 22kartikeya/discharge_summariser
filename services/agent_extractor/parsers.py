"""Heuristic extractors for structured discharge text / JSON (no LLM required)."""

from __future__ import annotations

import json
import re
from typing import Any


def try_parse_json_case(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw.startswith("{") and not raw.startswith("["):
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict):
        return data
    return None


def _line_value(text: str, labels: tuple[str, ...]) -> str | None:
    for label in labels:
        pattern = rf"(?im)^\s*{re.escape(label)}\s*[:.]?\s*(.+?)\s*$"
        m = re.search(pattern, text)
        if m:
            return m.group(1).strip()
    return None


def _section(text: str, header: str) -> str:
    pattern = rf"(?is){re.escape(header)}\s*-+\s*(.*?)(?=\n----|\n====|\n[A-Z][A-Z /\-]{{6,}}\n|$)"
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def parse_prescription_table(section: str) -> list[dict[str, Any]]:
    meds: list[dict[str, Any]] = []
    for line in section.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("sl.no") or line.startswith("Nr."):
            continue
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            continue
        # formats: sl | name | strength | dosage | freq | route | ...
        if parts[0].isdigit() or parts[0].replace(".", "").isdigit():
            name = parts[1]
            strength = parts[2] if len(parts) > 2 else None
            dosage = parts[3] if len(parts) > 3 else None
            frequency = parts[4] if len(parts) > 4 else None
            route = parts[5] if len(parts) > 5 else None
        else:
            name = parts[0]
            strength = parts[1] if len(parts) > 1 else None
            dosage = parts[2] if len(parts) > 2 else None
            frequency = parts[3] if len(parts) > 3 else None
            route = parts[4] if len(parts) > 4 else None
        if not name or name.lower() in {"medicine name", "geneesmiddel"}:
            continue
        meds.append(
            {
                "name": name,
                "strength": strength,
                "dosage": dosage,
                "frequency": frequency,
                "route": route,
            }
        )
    return meds


def parse_labeled_discharge(text: str) -> dict[str, Any]:
    """Parse English (and similar) labeled discharge summaries like P1019."""
    patient_id = _line_value(text, ("Patient ID", "Patiëntnummer", "Patient Id"))
    name = _line_value(text, ("Patient Name", "Naam", "Patient"))
    age = _line_value(text, ("Age",))
    gender = _line_value(text, ("Gender", "Sex", "Geslacht"))
    address = _line_value(text, ("Address", "Adres"))
    admission = _line_value(text, ("Admission Date", "Opnamedatum"))
    discharge = _line_value(text, ("Discharge Date", "Ontslagdatum"))
    ward = _line_value(text, ("Ward", "Afdeling"))
    bed = _line_value(text, ("Bed No.", "Bed No", "Bed"))
    attending = _line_value(text, ("Attending Physician", "Specialisme"))
    consulting = _line_value(text, ("Consulting Doctors",))
    language = _line_value(text, ("Language of Record", "Taal van dossier", "Language"))
    discharge_ok_raw = _line_value(text, ("Discharge OK", "Ontslag goedgekeurd", "Discharge Approved"))

    dx_section = _section(text, "DISCHARGE DIAGNOSIS") or _section(text, "ONTSLAGDIAGNOSE")
    diagnoses: list[str] = []
    for line in dx_section.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^\d+\.\s*", "", line)
        if line:
            diagnoses.append(line)

    allergy_section = _section(text, "ALLERGIES") or _section(text, "ALLERGIEËN")
    allergies = [
        re.sub(r"^[-•]\s*", "", ln).strip()
        for ln in allergy_section.splitlines()
        if ln.strip() and not ln.strip().startswith("---")
    ]

    rx_section = (
        _section(text, "DISCHARGE PRESCRIPTIONS")
        or _section(text, "ONTSLAGRECEPTEN")
        or _section(text, "MEDICATIONS")
    )
    medications = parse_prescription_table(rx_section)

    follow = _line_value(text, ("Follow-up", "Follow Up", "VERVOLGAFSPRAAK"))
    if not follow:
        fu_sec = _section(text, "FOLLOW-UP") or _section(text, "VERVOLGAFSPRAAK")
        if fu_sec:
            follow = " ".join(
                re.sub(r"^[-•]\s*", "", ln).strip()
                for ln in fu_sec.splitlines()
                if ln.strip()
            )

    instructions = _section(text, "DISCHARGE INSTRUCTIONS") or _section(
        text, "ONTSLAGINSTRUCTIES"
    )

    discharge_ok: bool | None = None
    if discharge_ok_raw:
        token = discharge_ok_raw.strip().upper()
        discharge_ok = token in {"YES", "Y", "TRUE", "JA", "OK", "1"}

    out: dict[str, Any] = {
        "patient_id": patient_id,
        "patient_name": name,
        "age": int(age) if age and age.isdigit() else age,
        "gender": gender,
        "address": address,
        "admission_date": admission,
        "discharge_date": discharge,
        "ward": ward,
        "bed_no": bed,
        "attending_physician": attending,
        "consulting_doctors": [c.strip() for c in consulting.split(";")]
        if consulting
        else None,
        "discharge_diagnosis": diagnoses or None,
        "allergies": allergies or None,
        "medications": medications,
        "follow_up_appointment": follow,
        "discharge_instructions": instructions or None,
        "discharge_ok": discharge_ok,
        "language": language,
    }
    return {k: v for k, v in out.items() if v is not None and v != ""}


def merge_case_dicts(*parts: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for part in parts:
        for key, value in part.items():
            if value is None or value == "" or value == []:
                continue
            if key not in merged or merged[key] in (None, "", []):
                merged[key] = value
            elif key == "medications" and isinstance(value, list):
                existing = list(merged.get("medications") or [])
                names = {
                    str(m.get("name") or m.get("medicine_name") or "").lower()
                    for m in existing
                    if isinstance(m, dict)
                }
                for med in value:
                    n = str(med.get("name") or med.get("medicine_name") or "").lower()
                    if n and n not in names:
                        existing.append(med)
                        names.add(n)
                merged["medications"] = existing
            elif key in {"discharge_diagnosis", "allergies", "consulting_doctors"} and isinstance(
                value, list
            ):
                existing = list(merged.get(key) or [])
                for item in value:
                    if item not in existing:
                        existing.append(item)
                merged[key] = existing
    return merged
