"""Phase 01 — skeleton layout and installable package checks."""

from pathlib import Path

import pytest

import discharge_ai


REQUIRED_SERVICES = [
    "mock_ehr",
    "mcp_clinical",
    "agent_extractor",
    "agent_validator",
    "agent_normalizer",
    "agent_monitor",
    "agent_summary",
    "agent_rag",
    "orchestrator",
    "hitl_dashboard",
]

REQUIRED_LIB_PACKAGES = [
    "domain",
    "application",
    "guardrails",
    "observability",
    "a2a_common",
    "mcp_client",
    "infra",
]

REQUIRED_DATA_DIRS = [
    "data/input/doctor_reports",
    "data/input/lab_reports",
    "data/input/bills",
    "data/vector_db",
    "data/reports",
    "data/sessions",
    "data/hitl",
]


@pytest.mark.phase1
def test_package_importable():
    assert discharge_ai.__version__ == "0.1.0"


@pytest.mark.phase1
def test_services_exist(project_root: Path):
    for name in REQUIRED_SERVICES:
        service_dir = project_root / "services" / name
        assert service_dir.is_dir(), f"missing services/{name}"
        assert (service_dir / "__init__.py").exists(), f"missing services/{name}/__init__.py"


@pytest.mark.phase1
def test_shared_library_packages(project_root: Path):
    lib = project_root / "src" / "discharge_ai"
    assert (lib / "__init__.py").exists()
    for name in REQUIRED_LIB_PACKAGES:
        assert (lib / name / "__init__.py").exists(), f"missing src/discharge_ai/{name}"


@pytest.mark.phase1
def test_data_and_scripts_layout(project_root: Path):
    for rel in REQUIRED_DATA_DIRS:
        assert (project_root / rel).is_dir(), f"missing {rel}"
    assert (project_root / "scripts").is_dir()
    assert (project_root / "configs").is_dir()
    assert (project_root / "pyproject.toml").exists()
    assert (project_root / "README.md").exists()
    assert (project_root / ".gitignore").exists()


@pytest.mark.phase1
def test_gitignore_excludes_secrets(project_root: Path):
    text = (project_root / ".gitignore").read_text()
    assert ".env" in text
    assert "__pycache__" in text
