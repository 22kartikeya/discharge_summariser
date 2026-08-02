"""Load FA5 Table 2 prompts from configs/prompts.yaml for MCP Prompts."""

from __future__ import annotations

from functools import lru_cache
from string import Template
from typing import Any

import yaml

from discharge_ai.infra.config import get_settings

TABLE2_PROMPT_NAMES = (
    "discharge-extraction-prompt",
    "ehr-cross-validation-prompt",
    "abbreviation-normalization-prompt",
    "summary-generation-prompt",
    "rag-answer-prompt",
)


@lru_cache(maxsize=1)
def load_prompts_config() -> dict[str, Any]:
    path = get_settings().abs_path(get_settings().paths.prompts_yaml)
    if not path.exists():
        raise FileNotFoundError(f"prompts.yaml missing: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    prompts = data.get("prompts") or {}
    if not isinstance(prompts, dict):
        raise ValueError("prompts.yaml must contain a 'prompts' mapping")
    return prompts


def get_prompt_entry(name: str) -> dict[str, Any]:
    prompts = load_prompts_config()
    if name not in prompts:
        raise KeyError(f"Unknown prompt: {name}")
    return prompts[name]


def render_prompt(name: str, **params: Any) -> str:
    entry = get_prompt_entry(name)
    template = entry.get("template") or ""
    # prompts.yaml uses {{var}} — convert to $-style for safe substitution
    # Avoid str.format because JSON braces in templates may appear later.
    converted = template.replace("{{", "${").replace("}}", "}")
    return Template(converted).safe_substitute(**{k: str(v) for k, v in params.items()})


def clear_prompts_cache() -> None:
    load_prompts_config.cache_clear()
