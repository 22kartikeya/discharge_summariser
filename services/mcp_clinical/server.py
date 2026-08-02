"""Primary MCP Clinical Tools server (:8200 /clinicaltools).

Phase 07: bootstrap + ping
Phase 08: Roots-aware Clinical Watcher
Phase 09: FA5 Table 1 Resources + Table 2 Prompts
Phase 10: Clinical Data Harvester
Phase 11: Medical Lang Bridge + Sampling
Phase 12: Rules Engine + Elicitation
Phase 13: EHR Validation Tool
Phase 14: Clinical Insight Reporter
"""

from __future__ import annotations

from typing import Any

from fastmcp import Context, FastMCP

from services.mcp_clinical.prompts.loader import render_prompt
from services.mcp_clinical.resources.file_resources import (
    discharge_report_text,
    lab_report_text,
    report_template_html,
)
from services.mcp_clinical.resources.rules_resources import (
    abbreviations_text,
    completeness_rules_text,
    cross_validation_rules_text,
)
from services.mcp_clinical.roots import roots_from_mcp_list
from services.mcp_clinical.tools.ehr_validator import run_ehr_validation
from services.mcp_clinical.tools.harvester import harvest_document
from services.mcp_clinical.tools.lang_bridge import run_lang_bridge
from services.mcp_clinical.tools.reporter import run_reporter
from services.mcp_clinical.tools.rules_engine import run_rules_engine
from services.mcp_clinical.tools.watcher import watch_documents

MCP_NAME = "clinical-tools"
MCP_PATH = "/clinicaltools"

mcp = FastMCP(
    name=MCP_NAME,
    instructions=(
        "Primary Clinical Tools MCP Server for FA5 Discharge AI. "
        "Exposes Tools, Resources, Prompts (Sampling/Elicitation/Roots wired in later phases)."
    ),
    version="0.1.0",
)


async def _safe_root_paths(ctx: Context | None) -> list | None:
    """List client Roots when supported; otherwise fall back to configured root."""
    if ctx is None:
        return None
    try:
        roots = await ctx.list_roots()
        return roots_from_mcp_list(list(roots or []))
    except Exception:  # noqa: BLE001 — clients may not implement Roots
        return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool
def ping() -> str:
    """Temporary health tool for bootstrap smoke tests."""
    return "pong"


@mcp.tool
async def clinical_watcher(
    patient_id: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Discover discharge/lab/bill files under MCP Roots.

    Args:
        patient_id: Optional patient id filter (e.g. P1022). No raw paths allowed.
    """
    root_paths = await _safe_root_paths(ctx)
    return watch_documents(patient_id=patient_id, root_paths=root_paths)


@mcp.tool
async def clinical_data_harvester(
    path_under_root: str,
    doc_type: str,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Extract text from a document path relative to MCP Roots.

    Args:
        path_under_root: Relative path under Roots (e.g. doctor_reports/P1019_….txt).
        doc_type: One of discharge | lab | bill.
    """
    root_paths = await _safe_root_paths(ctx)
    return harvest_document(
        path_under_root=path_under_root,
        doc_type=doc_type,
        root_paths=root_paths,
    )


@mcp.tool
async def medical_lang_bridge(
    text: str,
    task: str = "translate",
    source_language: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Translate or normalize clinical text via MCP Sampling (client LLM).

    Args:
        text: Source clinical text.
        task: translate | abbreviate
        source_language: Optional language hint (e.g. nl, hi, en).
    """
    if ctx is None:
        return {
            "error": {
                "code": "LANG_BRIDGE_FAILED",
                "message": "MCP Context required for Sampling",
            },
            "text": None,
            "confidence": None,
            "model_used": None,
        }
    return await run_lang_bridge(
        text=text,
        task=task,
        source_language=source_language,
        sample_fn=ctx.sample,
    )


@mcp.tool
async def clinical_rules_engine(
    case: dict[str, Any],
    mode: str = "completeness",
    allow_elicit: bool = True,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Completeness rules + optional soft-gap elicitation (HITL-1).

    Args:
        case: Clinical case dict (aliases accepted; canonicalized internally).
        mode: Currently only 'completeness'.
        allow_elicit: If true and soft gaps exist, request MCP elicit (never for blocking).
    """
    elicit_fn = ctx.elicit if (ctx is not None and allow_elicit) else None
    return await run_rules_engine(
        case=case,
        mode=mode,
        allow_elicit=allow_elicit,
        elicit_fn=elicit_fn,
    )


@mcp.tool
def ehr_validation_tool(case: dict[str, Any]) -> dict[str, Any]:
    """Cross-validate a clinical case against the Mock EHR (FA5 Table 4).

    Args:
        case: Clinical case dict including patient_id and medications/allergies/etc.
    """
    return run_ehr_validation(case=case)


@mcp.tool
def clinical_insight_reporter(
    case: dict[str, Any],
    trace_id: str,
    validation_partial: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write JSON/HTML/PDF audit reports under data/reports/{patient_id}/.

    Args:
        case: Clinical case dict.
        trace_id: Pipeline trace id.
        validation_partial: Findings / completeness / EHR validation slice.
        risk: Optional risk assessment dict.
    """
    return run_reporter(
        case=case,
        validation_partial=validation_partial,
        risk=risk,
        trace_id=trace_id,
    )


# ---------------------------------------------------------------------------
# Resources — FA5 Table 1
# ---------------------------------------------------------------------------


@mcp.resource("resource://clinical-rules/completeness")
def resource_clinical_rules_completeness() -> str:
    """Completeness rules from rules.yaml."""
    return completeness_rules_text()


@mcp.resource("resource://clinical-rules/cross-validation")
def resource_clinical_rules_cross_validation() -> str:
    """Cross-validation / risk / business rules from rules.yaml."""
    return cross_validation_rules_text()


@mcp.resource("resource://discharge-report/{patient_id}")
def resource_discharge_report(patient_id: str) -> str:
    """Raw discharge document text for a patient."""
    return discharge_report_text(patient_id)


@mcp.resource("resource://lab-report/{patient_id}")
def resource_lab_report(patient_id: str) -> str:
    """Raw lab report text for a patient."""
    return lab_report_text(patient_id)


@mcp.resource("resource://report-template/html")
def resource_report_template_html() -> str:
    """HTML discharge/audit report template."""
    return report_template_html()


@mcp.resource("resource://medical-abbreviations")
def resource_medical_abbreviations() -> str:
    """Abbreviation expansion dictionary from rules.yaml."""
    return abbreviations_text()


# ---------------------------------------------------------------------------
# Prompts — FA5 Table 2
# ---------------------------------------------------------------------------


@mcp.prompt("discharge-extraction-prompt")
def prompt_discharge_extraction(language: str = "en", doc_types: str = "discharge,lab,bill") -> str:
    """Extract structured clinical fields from documents."""
    return render_prompt(
        "discharge-extraction-prompt",
        language=language,
        doc_types=doc_types,
    )


@mcp.prompt("ehr-cross-validation-prompt")
def prompt_ehr_cross_validation(patient_id: str = "P0000") -> str:
    """Cross-validate extracted case against EHR chart."""
    return render_prompt("ehr-cross-validation-prompt", patient_id=patient_id)


@mcp.prompt("abbreviation-normalization-prompt")
def prompt_abbreviation_normalization(source_language: str = "en") -> str:
    """Expand medical abbreviations and normalize clinical language."""
    return render_prompt(
        "abbreviation-normalization-prompt",
        source_language=source_language,
    )


@mcp.prompt("summary-generation-prompt")
def prompt_summary_generation(risk_level: str = "Low", audience: str = "patient") -> str:
    """Generate a patient-friendly discharge summary."""
    return render_prompt(
        "summary-generation-prompt",
        risk_level=risk_level,
        audience=audience,
    )


@mcp.prompt("rag-answer-prompt")
def prompt_rag_answer(context_length: str = "2000") -> str:
    """Answer clinical questions grounded only in retrieved context."""
    return render_prompt("rag-answer-prompt", context_length=context_length)


def create_http_app(path: str = MCP_PATH):
    """ASGI app exposing streamable HTTP MCP at `path`."""
    return mcp.http_app(path=path, transport="http")


def get_mcp() -> FastMCP:
    return mcp
