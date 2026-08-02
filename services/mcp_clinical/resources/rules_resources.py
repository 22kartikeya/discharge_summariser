"""Load slices of rules.yaml and related clinical config for MCP Resources."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from discharge_ai.infra.config import get_settings


@lru_cache(maxsize=1)
def load_rules() -> dict[str, Any]:
    path = get_settings().abs_path(get_settings().paths.rules_yaml)
    if not path.exists():
        raise FileNotFoundError(f"rules.yaml missing: {path}. Run scripts/seed_input.py")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("rules.yaml must be a mapping")
    return data


def completeness_rules_text() -> str:
    rules = load_rules()
    slice_ = {
        "mandatory_clinical_fields": rules.get("mandatory_clinical_fields", []),
        "mandatory_prescription_fields": rules.get("mandatory_prescription_fields", []),
    }
    return yaml.safe_dump(slice_, sort_keys=False)


def cross_validation_rules_text() -> str:
    rules = load_rules()
    slice_ = {
        "clinical_validation_policies": rules.get("clinical_validation_policies", {}),
        "risk_scoring_matrix": rules.get("risk_scoring_matrix", {}),
        "business_rules": rules.get("business_rules", {}),
        "quality_thresholds": rules.get("quality_thresholds", {}),
    }
    return yaml.safe_dump(slice_, sort_keys=False)


def abbreviations_text() -> str:
    rules = load_rules()
    abbrev = (
        rules.get("normalization_standards", {}).get("abbreviation_map", {})
    )
    return yaml.safe_dump({"abbreviation_map": abbrev}, sort_keys=False)


def clear_rules_cache() -> None:
    load_rules.cache_clear()
