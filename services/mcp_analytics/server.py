"""Secondary MCP Analytics server (:8201 /analyticstools).

Phase 15: calculate_risk_score, get_population_benchmarks, generate_risk_heatmap
"""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP

from services.mcp_analytics.tools import (
    calculate_risk_score as calc_risk,
    population_benchmarks,
    risk_heatmap,
)

MCP_NAME = "analytics-tools"
MCP_PATH = "/analyticstools"

mcp = FastMCP(
    name=MCP_NAME,
    instructions=(
        "Secondary Analytics MCP Server for FA5 Discharge AI. "
        "Risk scoring, population benchmarks, and risk heatmaps."
    ),
    version="0.1.0",
)


@mcp.tool
def ping() -> str:
    """Health tool for analytics MCP smoke tests."""
    return "pong-analytics"


@mcp.tool
def calculate_risk_score(
    findings: list[dict[str, Any]] | None = None,
    translation_confidence: float | None = None,
    service_line: str | None = None,
) -> dict[str, Any]:
    """Score findings using rules.yaml weights, thresholds (2/8), and hard guardrails.

    Args:
        findings: List of Finding-like dicts (rule_id, weight_key?, weight?, severity?).
        translation_confidence: Optional 0-1 confidence; below threshold adds weight + guardrail.
        service_line: Optional service line (pediatric/obstetric/oncology force HITL).
    """
    return calc_risk(
        findings=findings,
        translation_confidence=translation_confidence,
        service_line=service_line,
    )


@mcp.tool
def get_population_benchmarks(
    diagnosis_codes: list[str] | None = None,
) -> dict[str, Any]:
    """Return stub population benchmarks for diagnosis codes.

    Args:
        diagnosis_codes: ICD-10 codes (e.g. E11.9, J18.9).
    """
    return population_benchmarks(diagnosis_codes=diagnosis_codes)


@mcp.tool
def generate_risk_heatmap(
    patient_id: str,
    findings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write an SVG risk heatmap under data/reports/{patient_id}/.

    Args:
        patient_id: Patient id (e.g. P1022).
        findings: Findings to visualize.
    """
    return risk_heatmap(patient_id=patient_id, findings=findings)


def create_http_app(path: str = MCP_PATH):
    return mcp.http_app(path=path, transport="http")


def get_mcp() -> FastMCP:
    return mcp
