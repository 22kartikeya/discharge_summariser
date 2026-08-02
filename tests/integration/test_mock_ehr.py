"""Phase 05 — Mock EHR deep integration tests (JSON SoT + API)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services.mock_ehr.app import app, reload_store


@pytest.fixture
def client(project_root: Path) -> TestClient:
    # Ensure JSON exists (export if needed)
    json_dir = project_root / "services" / "mock_ehr" / "json"
    if not (json_dir / "patients.json").exists():
        import subprocess
        import sys

        subprocess.check_call([sys.executable, str(project_root / "scripts" / "export_ehr_json.py")])
    reload_store()
    return TestClient(app)


@pytest.mark.phase5
def test_five_json_files_exist_and_load(project_root: Path):
    json_dir = project_root / "services" / "mock_ehr" / "json"
    required = [
        "patients.json",
        "medications.json",
        "allergies.json",
        "labs.json",
        "care_plans.json",
    ]
    for name in required:
        path = json_dir / name
        assert path.exists(), f"missing {name} — run python scripts/export_ehr_json.py"
        data = json.loads(path.read_text())
        assert isinstance(data, dict)
        assert len(data) >= 24


@pytest.mark.phase5
def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["patients"] >= 24


@pytest.mark.phase5
def test_list_patients_has_full_cohort(client: TestClient):
    r = client.get("/patients")
    assert r.status_code == 200
    ids = set(r.json()["patient_ids"])
    assert len(ids) >= 24
    for pid in ("P1019", "P1020", "P1021", "P1022", "P1023", "P1024", "P1001", "P1004"):
        assert pid in ids


@pytest.mark.phase5
def test_p1022_penicillin_allergy(client: TestClient):
    r = client.get("/patients/P1022/allergies")
    assert r.status_code == 200
    allergies = r.json()["allergies"]
    assert "Penicillin" in allergies


@pytest.mark.phase5
def test_p1019_clean_allergies(client: TestClient):
    r = client.get("/patients/P1019/allergies")
    assert r.status_code == 200
    assert r.json()["allergies"] == []


@pytest.mark.phase5
def test_patient_chart_aggregate(client: TestClient):
    r = client.get("/patients/P1022/chart")
    assert r.status_code == 200
    body = r.json()
    assert body["patient"]["patient_name"] == "Daan Bakker"
    assert "Penicillin" in body["allergies"]
    assert isinstance(body["medications"], list)
    assert body["care_plan"] is not None


@pytest.mark.phase5
def test_unknown_patient_404(client: TestClient):
    r = client.get("/patients/P9999")
    assert r.status_code == 404
    r2 = client.get("/patients/P9999/allergies")
    assert r2.status_code == 404


@pytest.mark.phase5
def test_guidelines_endpoint(client: TestClient):
    r = client.get("/guidelines/E11.9")
    assert r.status_code == 200
    assert "Diabetes" in r.json()["diagnosis"]
    missing = client.get("/guidelines/NOPE")
    assert missing.status_code == 404


@pytest.mark.phase5
def test_medications_and_labs_and_care_plan(client: TestClient):
    meds = client.get("/patients/P1019/medications")
    assert meds.status_code == 200
    assert isinstance(meds.json()["medications"], list)

    labs = client.get("/patients/P1019/labs")
    assert labs.status_code == 200
    assert isinstance(labs.json()["labs"], list)

    plan = client.get("/patients/P1019/care-plan")
    assert plan.status_code == 200
    assert "care_plan" in plan.json()


@pytest.mark.phase5
def test_json_is_source_of_truth_not_only_memory(project_root: Path, client: TestClient):
    """Mutating the JSON file + reload must change API output (proves file SoT)."""
    allergies_path = project_root / "services" / "mock_ehr" / "json" / "allergies.json"
    original = json.loads(allergies_path.read_text())
    try:
        # temporarily add a marker allergy for P1019
        data = json.loads(allergies_path.read_text())
        data["P1019"] = ["TEST_MARKER_ALLERGY"]
        allergies_path.write_text(json.dumps(data, indent=2) + "\n")
        reload_store()
        r = client.get("/patients/P1019/allergies")
        assert "TEST_MARKER_ALLERGY" in r.json()["allergies"]
    finally:
        allergies_path.write_text(json.dumps(original, indent=2, ensure_ascii=False) + "\n")
        reload_store()
