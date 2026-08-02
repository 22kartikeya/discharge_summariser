"""Mock EHR FastAPI service — loads 5 JSON files as source of truth.

Run:
  uvicorn services.mock_ehr.app:app --host 127.0.0.1 --port 8050
  # or
  python -m services.mock_ehr
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

JSON_DIR = Path(__file__).resolve().parent / "json"

REQUIRED_FILES = (
    "patients.json",
    "medications.json",
    "allergies.json",
    "labs.json",
    "care_plans.json",
)


@lru_cache(maxsize=1)
def _load_store() -> dict[str, Any]:
    missing = [f for f in REQUIRED_FILES if not (JSON_DIR / f).exists()]
    if missing:
        raise RuntimeError(
            f"Mock EHR JSON missing: {missing}. Run: python scripts/export_ehr_json.py"
        )
    store: dict[str, Any] = {}
    for name in REQUIRED_FILES:
        store[name.removesuffix(".json")] = json.loads((JSON_DIR / name).read_text(encoding="utf-8"))
    guidelines_path = JSON_DIR / "guidelines.json"
    store["guidelines"] = (
        json.loads(guidelines_path.read_text(encoding="utf-8")) if guidelines_path.exists() else {}
    )
    return store


def reload_store() -> None:
    _load_store.cache_clear()


app = FastAPI(
    title="Mock EHR",
    version="0.1.0",
    description="FA5 Mock EHR — 5 JSON files are the source of truth.",
)


@app.get("/health")
def health() -> dict[str, Any]:
    store = _load_store()
    return {
        "status": "ok",
        "patients": len(store["patients"]),
        "json_dir": str(JSON_DIR),
    }


@app.get("/patients")
def list_patients() -> dict[str, Any]:
    store = _load_store()
    return {"count": len(store["patients"]), "patient_ids": sorted(store["patients"].keys())}


@app.get("/patients/{patient_id}")
def get_patient(patient_id: str) -> dict[str, Any]:
    store = _load_store()
    patient = store["patients"].get(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Unknown patient_id: {patient_id}")
    return patient


@app.get("/patients/{patient_id}/medications")
def get_medications(patient_id: str) -> dict[str, Any]:
    _require_patient(patient_id)
    store = _load_store()
    return {"patient_id": patient_id, "medications": store["medications"].get(patient_id, [])}


@app.get("/patients/{patient_id}/allergies")
def get_allergies(patient_id: str) -> dict[str, Any]:
    _require_patient(patient_id)
    store = _load_store()
    return {"patient_id": patient_id, "allergies": store["allergies"].get(patient_id, [])}


@app.get("/patients/{patient_id}/labs")
def get_labs(patient_id: str) -> dict[str, Any]:
    _require_patient(patient_id)
    store = _load_store()
    return {"patient_id": patient_id, "labs": store["labs"].get(patient_id, [])}


@app.get("/patients/{patient_id}/care-plan")
def get_care_plan(patient_id: str) -> dict[str, Any]:
    _require_patient(patient_id)
    store = _load_store()
    plan = store["care_plans"].get(patient_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f"No care plan for {patient_id}")
    return {"patient_id": patient_id, "care_plan": plan}


@app.get("/patients/{patient_id}/chart")
def get_full_chart(patient_id: str) -> dict[str, Any]:
    """Convenience aggregate used by the EHR Validation Tool later."""
    store = _load_store()
    patient = store["patients"].get(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Unknown patient_id: {patient_id}")
    return {
        "patient": patient,
        "medications": store["medications"].get(patient_id, []),
        "allergies": store["allergies"].get(patient_id, []),
        "labs": store["labs"].get(patient_id, []),
        "care_plan": store["care_plans"].get(patient_id),
    }


@app.get("/guidelines")
def list_guidelines() -> dict[str, Any]:
    store = _load_store()
    return {"guidelines": store["guidelines"]}


@app.get("/guidelines/{code}")
def get_guideline(code: str) -> dict[str, Any]:
    store = _load_store()
    item = store["guidelines"].get(code)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Unknown guideline code: {code}")
    return {"code": code, **item}


def _require_patient(patient_id: str) -> None:
    store = _load_store()
    if patient_id not in store["patients"]:
        raise HTTPException(status_code=404, detail=f"Unknown patient_id: {patient_id}")


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_request, exc: RuntimeError):
    return JSONResponse(status_code=500, content={"detail": str(exc)})
