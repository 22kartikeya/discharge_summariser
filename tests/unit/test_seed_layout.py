"""Phase 03 — data seed layout and rules copy tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

DEMO_PATIENTS = ["P1019", "P1020", "P1021", "P1022", "P1023", "P1024"]
TYPE_FOLDERS = ["doctor_reports", "lab_reports", "bills"]


def _load_seed_module(project_root: Path):
    path = project_root / "scripts" / "seed_input.py"
    spec = importlib.util.spec_from_file_location("seed_input", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.phase3
def test_seed_creates_type_folders_and_rules(project_root: Path):
    seed = _load_seed_module(project_root)
    result = seed.seed(project_root)

    for folder in TYPE_FOLDERS:
        assert (project_root / "data" / "input" / folder).is_dir()
        assert result["copied"][folder] > 0

    rules = project_root / "configs" / "rules.yaml"
    assert rules.is_file()
    data = yaml.safe_load(rules.read_text())
    assert isinstance(data, dict)
    assert len(result["rules_version"]) == 64  # sha256 hex


@pytest.mark.phase3
def test_seed_idempotent(project_root: Path):
    seed = _load_seed_module(project_root)
    first = seed.seed(project_root)
    second = seed.seed(project_root)
    assert first["rules_version"] == second["rules_version"]
    assert first["copied"] == second["copied"]


@pytest.mark.phase3
def test_demo_patients_present(project_root: Path):
    seed = _load_seed_module(project_root)
    seed.seed(project_root)
    missing = seed.verify_demo_patients(project_root)
    assert missing == []

    assert (project_root / "data/input/doctor_reports/P1019_thomas_wright.txt").exists()
    assert (project_root / "data/input/lab_reports/P1019_labs.txt").exists()
    assert (project_root / "data/input/bills/P1019_bill.json").exists()
    assert (project_root / "data/input/doctor_reports/P1022_daan_bakker.png").exists()
    assert (project_root / "data/input/doctor_reports/P1022_daan_bakker.png.ocr.txt").exists()


@pytest.mark.phase3
def test_not_patient_nested_layout(project_root: Path):
    """Runtime layout must be type folders, not data/input/P001/."""
    seed = _load_seed_module(project_root)
    seed.seed(project_root)
    input_root = project_root / "data" / "input"
    for name in DEMO_PATIENTS:
        assert not (input_root / name).is_dir()


@pytest.mark.phase3
def test_runtime_data_dirs_exist(project_root: Path):
    seed = _load_seed_module(project_root)
    seed.ensure_runtime_dirs(project_root)
    for rel in ("data/reports", "data/vector_db", "data/sessions", "data/hitl"):
        assert (project_root / rel).is_dir()


@pytest.mark.phase3
def test_sha256_helper_stable(project_root: Path):
    seed = _load_seed_module(project_root)
    seed.seed(project_root)
    path = project_root / "configs" / "rules.yaml"
    assert seed.sha256_file(path) == seed.sha256_file(path)
