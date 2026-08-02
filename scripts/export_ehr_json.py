#!/usr/bin/env python3
"""Export documentation/mock_ehr/data.py dicts into 5 JSON source-of-truth files.

Outputs (FA5 Table 14):
  services/mock_ehr/json/patients.json
  services/mock_ehr/json/medications.json
  services/mock_ehr/json/allergies.json
  services/mock_ehr/json/labs.json
  services/mock_ehr/json/care_plans.json

Also writes optional guidelines.json for the guidelines endpoint.

Usage:
  python scripts/export_ehr_json.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_EHR = PROJECT_ROOT / "documentation" / "mock_ehr"
OUT_DIR = PROJECT_ROOT / "services" / "mock_ehr" / "json"


def main() -> int:
    sys.path.insert(0, str(DOC_EHR))
    import data  # type: ignore  # noqa: E402 — starter kit module

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = {
        "patients.json": data.PATIENTS,
        "medications.json": data.MED_ORDERS,
        "allergies.json": data.ALLERGIES,
        "labs.json": data.LABS,
        "care_plans.json": data.CARE_PLANS,
        "guidelines.json": data.GUIDELINES,
    }

    for name, payload in mapping.items():
        path = OUT_DIR / name
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(payload)} keys)")

    # Sanity: demo allergy case
    allergies = data.ALLERGIES
    assert "Penicillin" in allergies["P1022"], "P1022 must have Penicillin allergy"
    assert len(data.PATIENTS) >= 24, "Expected full P1001–P1024 cohort"
    print(f"OK — {len(data.PATIENTS)} patients exported")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
