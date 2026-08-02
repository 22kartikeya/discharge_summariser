"""Load risk scoring matrix from rules.yaml."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml

from discharge_ai.infra.config import get_settings


@lru_cache(maxsize=1)
def load_risk_matrix() -> dict[str, Any]:
    path = get_settings().abs_path(get_settings().paths.rules_yaml)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    matrix = raw.get("risk_scoring_matrix") or {}
    quality = raw.get("quality_thresholds") or {}
    return {
        "weights": {str(k): float(v) for k, v in (matrix.get("weights") or {}).items()},
        "low_max": float((matrix.get("thresholds") or {}).get("low_max", 2)),
        "medium_max": float((matrix.get("thresholds") or {}).get("medium_max", 8)),
        "hard_guardrails": list(matrix.get("hitl_hard_guardrails") or []),
        "translation_confidence_min": float(
            quality.get("translation_confidence_min", 0.70)
        ),
    }


def clear_risk_matrix_cache() -> None:
    load_risk_matrix.cache_clear()
