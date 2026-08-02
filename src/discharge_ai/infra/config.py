"""Centralized settings loader — YAML defaults + environment overrides.

Usage:
    from discharge_ai.infra.config import get_settings
    settings = get_settings()
    print(settings.ports.mock_ehr)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _detect_project_root() -> Path:
    """Walk up from this file until pyproject.toml is found."""
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    env = os.getenv("PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    return Path.cwd().resolve()


class Ports(BaseModel):
    mock_ehr: int = 8050
    mcp_primary: int = 8200
    agent_extractor: int = 8100
    agent_validator: int = 8101
    agent_normalizer: int = 8102
    agent_monitor: int = 8103
    agent_summary: int = 8104
    agent_rag: int = 8105
    host_orchestrator: int = 8083
    hitl_dashboard: int = 8501


class Urls(BaseModel):
    ehr_base_url: str = "http://127.0.0.1:8050"
    mcp_primary_url: str = "http://127.0.0.1:8200/clinicaltools"
    push_webhook_url: str = "http://127.0.0.1:8083/push"


class Paths(BaseModel):
    data_input: str = "data/input"
    data_reports: str = "data/reports"
    data_vector_db: str = "data/vector_db"
    data_sessions: str = "data/sessions"
    data_hitl: str = "data/hitl"
    rules_yaml: str = "configs/rules.yaml"
    prompts_yaml: str = "configs/prompts.yaml"


class Auth(BaseModel):
    header_name: str = "X-Agent-Auth-Token"
    token: str = "change-me-local-dev"


class Llm(BaseModel):
    mode: str = "live"
    primary_model: str = "nova-lite"
    fallback_model: str = "command-r-plus"
    embedding_model: str = "cohere.embed-english-v3"
    timeout_seconds: int = 60


class Timeouts(BaseModel):
    a2a_seconds: int = 120
    mcp_seconds: int = 60
    ehr_seconds: int = 15


class Langfuse(BaseModel):
    enabled: bool = False
    host: str = ""
    public_key: str = ""
    secret_key: str = ""


class Ocr(BaseModel):
    tesseract_enabled: bool = False


class Settings(BaseModel):
    """Merged application settings (YAML + env)."""

    project_root: Path
    bind_host: str = "127.0.0.1"
    ports: Ports = Field(default_factory=Ports)
    urls: Urls = Field(default_factory=Urls)
    paths: Paths = Field(default_factory=Paths)
    auth: Auth = Field(default_factory=Auth)
    llm: Llm = Field(default_factory=Llm)
    timeouts: Timeouts = Field(default_factory=Timeouts)
    langfuse: Langfuse = Field(default_factory=Langfuse)
    ocr: Ocr = Field(default_factory=Ocr)

    @property
    def roots_uri(self) -> str:
        """MCP Roots URI for the approved input folder."""
        root = (self.project_root / self.paths.data_input).resolve()
        return root.as_uri()

    def abs_path(self, relative: str) -> Path:
        return (self.project_root / relative).resolve()

    def port_map(self) -> dict[str, int]:
        return self.ports.model_dump()


class EnvOverrides(BaseSettings):
    """Environment-only overrides. Empty values are ignored."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    PROJECT_ROOT: str | None = None
    AGENT_AUTH_TOKEN: str | None = None
    BIND_HOST: str | None = None
    EHR_BASE_URL: str | None = None
    MCP_PRIMARY_URL: str | None = None
    PUSH_WEBHOOK_URL: str | None = None
    LLM_MODE: str | None = None
    REPORTS_DIR: str | None = None
    AWS_ACCESS_KEY_ID: str | None = None
    AWS_SECRET_ACCESS_KEY: str | None = None
    AWS_REGION_NAME: str | None = None
    BEDROCK_PRIMARY_MODEL_ID: str | None = None
    BEDROCK_FALLBACK_MODEL_ID: str | None = None
    BEDROCK_EMBEDDING_MODEL_ID: str | None = None
    BEDROCK_MAX_TOKENS: str | None = None
    TESSERACT_ENABLED: str | None = None
    LANGFUSE_ENABLED: str | None = None
    LANGFUSE_HOST: str | None = None
    LANGFUSE_BASE_URL: str | None = None
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None


FA5_REQUIRED_PORTS = {
    "mock_ehr": 8050,
    "mcp_primary": 8200,
    "agent_extractor": 8100,
    "agent_validator": 8101,
    "agent_normalizer": 8102,
    "agent_monitor": 8103,
    "agent_summary": 8104,
    "agent_rag": 8105,
    "host_orchestrator": 8083,
    "hitl_dashboard": 8501,
}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _truthy(value: str | None) -> bool | None:
    if value is None or value == "":
        return None
    return value.strip().lower() in {"1", "true", "yes", "on"}


def build_settings(
    project_root: Path | None = None,
    config_path: Path | None = None,
) -> Settings:
    """Build settings from agent_config.yaml + environment (env wins)."""
    root = Path(project_root).resolve() if project_root else _detect_project_root()
    yaml_path = config_path or (root / "configs" / "agent_config.yaml")
    raw = _load_yaml(yaml_path)
    env = EnvOverrides()

    if env.PROJECT_ROOT:
        root = Path(env.PROJECT_ROOT).resolve()

    ports = Ports(**(raw.get("ports") or {}))
    urls = Urls(**(raw.get("urls") or {}))
    paths = Paths(**(raw.get("paths") or {}))
    auth = Auth(**(raw.get("auth") or {}))
    llm = Llm(**(raw.get("llm") or {}))
    timeouts = Timeouts(**(raw.get("timeouts") or {}))
    langfuse = Langfuse(**(raw.get("langfuse") or {}))
    ocr = Ocr(**(raw.get("ocr") or {}))

    bind_host = (raw.get("bind") or {}).get("host", "127.0.0.1")

    # Environment overrides (win over YAML)
    if env.BIND_HOST:
        bind_host = env.BIND_HOST
    if env.AGENT_AUTH_TOKEN:
        auth.token = env.AGENT_AUTH_TOKEN
    if env.EHR_BASE_URL:
        urls.ehr_base_url = env.EHR_BASE_URL
    if env.MCP_PRIMARY_URL:
        urls.mcp_primary_url = env.MCP_PRIMARY_URL
    if env.PUSH_WEBHOOK_URL:
        urls.push_webhook_url = env.PUSH_WEBHOOK_URL
    if env.LLM_MODE:
        llm.mode = env.LLM_MODE
    if env.REPORTS_DIR:
        paths.data_reports = env.REPORTS_DIR
    tesseract = _truthy(env.TESSERACT_ENABLED)
    if tesseract is not None:
        ocr.tesseract_enabled = tesseract
    lf_enabled = _truthy(env.LANGFUSE_ENABLED)
    if lf_enabled is not None:
        langfuse.enabled = lf_enabled
    # Prefer HOST; accept BASE_URL (Langfuse cloud docs naming)
    if env.LANGFUSE_HOST:
        langfuse.host = env.LANGFUSE_HOST
    elif env.LANGFUSE_BASE_URL:
        langfuse.host = env.LANGFUSE_BASE_URL
    if env.LANGFUSE_PUBLIC_KEY:
        langfuse.public_key = env.LANGFUSE_PUBLIC_KEY
    if env.LANGFUSE_SECRET_KEY:
        langfuse.secret_key = env.LANGFUSE_SECRET_KEY

    settings = Settings(
        project_root=root,
        bind_host=bind_host,
        ports=ports,
        urls=urls,
        paths=paths,
        auth=auth,
        llm=llm,
        timeouts=timeouts,
        langfuse=langfuse,
        ocr=ocr,
    )
    _validate_ports(settings)
    return settings


def _validate_ports(settings: Settings) -> None:
    actual = settings.port_map()
    missing = [k for k in FA5_REQUIRED_PORTS if k not in actual]
    if missing:
        raise ValueError(f"Missing FA5 ports in config: {missing}")
    wrong = {k: (actual[k], v) for k, v in FA5_REQUIRED_PORTS.items() if actual[k] != v}
    if wrong:
        raise ValueError(f"FA5 port map mismatch: {wrong}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton for the process."""
    return build_settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()


def main() -> None:
    """CLI: python -m discharge_ai.infra.config"""
    s = get_settings()
    print(f"project_root: {s.project_root}")
    print(f"roots_uri:    {s.roots_uri}")
    print(f"bind_host:    {s.bind_host}")
    print(f"llm.mode:     {s.llm.mode}")
    print("ports:")
    for name, port in s.port_map().items():
        print(f"  {name}: {port}")
    print("urls:")
    for name, url in s.urls.model_dump().items():
        print(f"  {name}: {url}")


if __name__ == "__main__":
    main()
