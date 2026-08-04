"""Analytics tool wrappers."""

from __future__ import annotations

from typing import Any

from discharge_ai.domain.risk import score_findings
from services.mcp_analytics.tools.benchmarks import get_benchmarks
from services.mcp_analytics.tools.heatmap import generate_risk_heatmap


def calculate_risk_score(
    findings: list[dict[str, Any]] | None = None,
    translation_confidence: float | None = None,
    service_line: str | None = None,
) -> dict[str, Any]:
    return score_findings(
        findings,
        translation_confidence=translation_confidence,
        service_line=service_line,
    )


def population_benchmarks(diagnosis_codes: list[str] | None = None) -> dict[str, Any]:
    return get_benchmarks(diagnosis_codes)


def risk_heatmap(
    patient_id: str,
    findings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    try:
        return generate_risk_heatmap(patient_id=patient_id, findings=findings)
    except Exception as exc:  # noqa: BLE001
        return {
            "error": {"code": "HEATMAP_FAILED", "message": str(exc)},
            "heatmap_uri": None,
        }
