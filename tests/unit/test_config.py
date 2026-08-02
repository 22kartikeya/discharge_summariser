"""Phase 02 — centralized configuration tests."""

import os
from pathlib import Path

import pytest

from discharge_ai.infra.config import (
    FA5_REQUIRED_PORTS,
    build_settings,
    clear_settings_cache,
    get_settings,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_settings_cache()
    yield
    clear_settings_cache()


@pytest.mark.phase2
def test_all_fa5_ports_present(project_root: Path):
    settings = build_settings(project_root=project_root)
    assert settings.port_map() == FA5_REQUIRED_PORTS


@pytest.mark.phase2
def test_roots_uri_points_at_data_input(project_root: Path):
    settings = build_settings(project_root=project_root)
    expected = (project_root / "data" / "input").resolve().as_uri()
    assert settings.roots_uri == expected
    assert settings.roots_uri.startswith("file://")


@pytest.mark.phase2
def test_env_overrides_ehr_url(project_root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EHR_BASE_URL", "http://127.0.0.1:9999")
    monkeypatch.setenv("AGENT_AUTH_TOKEN", "test-token-xyz")
    monkeypatch.setenv("LLM_MODE", "live")
    settings = build_settings(project_root=project_root)
    assert settings.urls.ehr_base_url == "http://127.0.0.1:9999"
    assert settings.auth.token == "test-token-xyz"
    assert settings.llm.mode == "live"


@pytest.mark.phase2
def test_env_overrides_bind_host(project_root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BIND_HOST", "0.0.0.0")
    settings = build_settings(project_root=project_root)
    assert settings.bind_host == "0.0.0.0"


@pytest.mark.phase2
def test_get_settings_cached(project_root: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROJECT_ROOT", str(project_root))
    clear_settings_cache()
    a = get_settings()
    b = get_settings()
    assert a is b


@pytest.mark.phase2
def test_abs_path_helper(project_root: Path):
    settings = build_settings(project_root=project_root)
    p = settings.abs_path("configs/agent_config.yaml")
    assert p == (project_root / "configs" / "agent_config.yaml").resolve()
    assert p.exists()


@pytest.mark.phase2
def test_prompts_yaml_has_table2_names(project_root: Path):
    import yaml

    path = project_root / "configs" / "prompts.yaml"
    data = yaml.safe_load(path.read_text())
    names = set(data["prompts"].keys())
    expected = {
        "discharge-extraction-prompt",
        "ehr-cross-validation-prompt",
        "abbreviation-normalization-prompt",
        "summary-generation-prompt",
        "rag-answer-prompt",
    }
    assert expected.issubset(names)


@pytest.mark.phase2
def test_env_example_documents_keys(project_root: Path):
    text = (project_root / ".env.example").read_text()
    for key in (
        "AGENT_AUTH_TOKEN",
        "EHR_BASE_URL",
        "MCP_PRIMARY_URL",
        "LLM_MODE",
        "BIND_HOST",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_REGION_NAME",
        "BEDROCK_PRIMARY_MODEL_ID",
        "BEDROCK_FALLBACK_MODEL_ID",
    ):
        assert key in text
