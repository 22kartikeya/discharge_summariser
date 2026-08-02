"""Clinical Insight Reporter — write JSON / HTML / PDF audit artifacts.

Contract:
  Input:  { case, validation_partial, risk, trace_id }
  Output: { json_uri, html_uri, pdf_uri, rules_version }

Files written under data/reports/{patient_id}/{patient_id}_audit.{json,html,pdf}
(confined to reports root; override via REPORTS_DIR).
"""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from discharge_ai.domain.canonicalize import canonicalize_case
from discharge_ai.domain.models import ClinicalCase, RiskAssessment
from discharge_ai.domain.risk import compute_risk_level
from discharge_ai.infra.config import get_settings
from services.mcp_clinical.tools.rules_engine import rules_version_sha256


class ReporterError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def reports_root() -> Path:
    """Absolute reports directory (REPORTS_DIR env wins via settings paths)."""
    settings = get_settings()
    return settings.abs_path(settings.paths.data_reports)


def ensure_under_reports(path: Path, root: Path | None = None) -> Path:
    root_resolved = (root or reports_root()).resolve()
    candidate = path.resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ReporterError(
            "PATH_TRAVERSAL",
            f"Report path escapes reports root: {path}",
        ) from exc
    return candidate


def _safe_patient_id(patient_id: str) -> str:
    pid = (patient_id or "").strip()
    if not re.fullmatch(r"P\d{3,6}", pid):
        # Allow synthetic test ids like P1019; reject path tricks
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,32}", pid):
            raise ReporterError("REPORT_FAILED", f"Invalid patient_id: {patient_id!r}")
    if ".." in pid or "/" in pid or "\\" in pid:
        raise ReporterError("PATH_TRAVERSAL", f"Invalid patient_id path: {patient_id!r}")
    return pid


def assemble_audit_payload(
    *,
    case: ClinicalCase | dict[str, Any],
    validation_partial: dict[str, Any] | None,
    risk: dict[str, Any] | RiskAssessment | None,
    trace_id: str,
) -> dict[str, Any]:
    clinical = case if isinstance(case, ClinicalCase) else canonicalize_case(case)
    version = rules_version_sha256()
    partial = dict(validation_partial or {})
    findings = list(partial.get("findings") or [])

    if isinstance(risk, RiskAssessment):
        risk_dict = risk.model_dump(mode="json")
    elif isinstance(risk, dict) and risk:
        risk_dict = risk
    else:
        # Derive a minimal risk from finding weights if present
        score = 0.0
        hard: list[str] = []
        for f in findings:
            if f.get("weight") is not None:
                score += float(f["weight"])
            if f.get("severity") == "Critical" and f.get("rule_id"):
                # map known hard guardrail keys
                rid = str(f["rule_id"])
                if "allergy" in rid:
                    hard.append("allergy_contradiction")
        risk_dict = compute_risk_level(score, hard_guardrails=hard).model_dump(mode="json")

    return {
        "patient_id": clinical.patient_id,
        "patient_name": clinical.patient_name,
        "trace_id": trace_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rules_version": version,
        "case": clinical.model_dump(mode="json"),
        "validation_partial": partial,
        "findings": findings,
        "risk": risk_dict,
        "discharge_blocked": bool(partial.get("discharge_blocked", False)),
        "recommendation": risk_dict.get("recommendation_yaml"),
    }


def _findings_rows_html(findings: list[dict[str, Any]]) -> str:
    if not findings:
        return "<tr><td colspan='3'>No findings</td></tr>"
    rows: list[str] = []
    for f in findings:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(f.get('rule_id') or ''))}</td>"
            f"<td>{html.escape(str(f.get('severity') or ''))}</td>"
            f"<td>{html.escape(str(f.get('message') or ''))}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def render_html(payload: dict[str, Any], template_text: str | None = None) -> str:
    settings = get_settings()
    if template_text is None:
        template_path = settings.abs_path("configs/templates/discharge_report.html")
        template_text = template_path.read_text(encoding="utf-8")

    risk = payload.get("risk") or {}
    replacements = {
        "{{patient_id}}": str(payload.get("patient_id") or ""),
        "{{patient_name}}": str(payload.get("patient_name") or ""),
        "{{risk_level}}": str(risk.get("level") or ""),
        "{{rules_version}}": str(payload.get("rules_version") or ""),
        "{{trace_id}}": str(payload.get("trace_id") or ""),
        "{{recommendation}}": str(payload.get("recommendation") or ""),
    }
    out = template_text
    for key, value in replacements.items():
        out = out.replace(key, html.escape(value))
    # Inject findings rows (replace comment placeholder or empty tbody)
    rows = _findings_rows_html(list(payload.get("findings") or []))
    if "<!-- {{findings_rows}} -->" in out:
        out = out.replace("<!-- {{findings_rows}} -->", rows)
    else:
        out = out.replace("<tbody>\n      \n    </tbody>", f"<tbody>\n{rows}\n    </tbody>")
        out = re.sub(
            r"<tbody>\s*</tbody>",
            f"<tbody>\n{rows}\n    </tbody>",
            out,
            count=1,
        )
    return out


def write_pdf(path: Path, payload: dict[str, Any]) -> None:
    """Minimal multi-page-capable PDF via fpdf2."""
    from fpdf import FPDF

    def _ascii(text: str) -> str:
        # Helvetica core font is Latin-1; replace fancy dashes / non-latin
        return (
            str(text)
            .replace("—", "-")
            .replace("–", "-")
            .replace("’", "'")
            .replace("“", '"')
            .replace("”", '"')
            .encode("latin-1", errors="replace")
            .decode("latin-1")
        )

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Discharge Audit Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    risk = payload.get("risk") or {}
    lines = [
        f"Patient: {payload.get('patient_name')} ({payload.get('patient_id')})",
        f"Trace: {payload.get('trace_id')}",
        f"Rules version: {payload.get('rules_version')}",
        f"Risk: {risk.get('level')} (score={risk.get('score')})",
        f"Recommendation: {payload.get('recommendation')}",
        "Findings:",
    ]
    for line in lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w=pdf.epw, h=6, text=_ascii(line))

    findings = list(payload.get("findings") or [])
    if not findings:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(w=pdf.epw, h=6, text="- None")
    for f in findings:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            w=pdf.epw,
            h=6,
            text=_ascii(
                f"- [{f.get('severity')}] {f.get('rule_id')}: {f.get('message')}"
            ),
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))


def write_audit_reports(
    payload: dict[str, Any],
    *,
    root: Path | None = None,
) -> dict[str, str]:
    """Write json/html/pdf under reports/{patient_id}/ and return file URIs."""
    pid = _safe_patient_id(str(payload.get("patient_id") or ""))
    base = (root or reports_root()).resolve()
    base.mkdir(parents=True, exist_ok=True)
    out_dir = ensure_under_reports(base / pid, base)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{pid}_audit"
    json_path = ensure_under_reports(out_dir / f"{stem}.json", base)
    html_path = ensure_under_reports(out_dir / f"{stem}.html", base)
    pdf_path = ensure_under_reports(out_dir / f"{stem}.pdf", base)

    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    html_path.write_text(render_html(payload), encoding="utf-8")
    write_pdf(pdf_path, payload)

    return {
        "json_uri": json_path.as_uri(),
        "html_uri": html_path.as_uri(),
        "pdf_uri": pdf_path.as_uri(),
        "json_path": str(json_path),
        "html_path": str(html_path),
        "pdf_path": str(pdf_path),
    }


def run_reporter(
    *,
    case: dict[str, Any] | ClinicalCase,
    validation_partial: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    trace_id: str,
) -> dict[str, Any]:
    """Assemble payload and write three audit formats."""
    try:
        if not trace_id or not str(trace_id).strip():
            raise ReporterError("REPORT_FAILED", "trace_id is required")
        payload = assemble_audit_payload(
            case=case,
            validation_partial=validation_partial,
            risk=risk,
            trace_id=trace_id,
        )
        if not payload.get("patient_id"):
            raise ReporterError("REPORT_FAILED", "case.patient_id is required")
        uris = write_audit_reports(payload)
        return {
            "json_uri": uris["json_uri"],
            "html_uri": uris["html_uri"],
            "pdf_uri": uris["pdf_uri"],
            "rules_version": payload["rules_version"],
            "paths": {
                "json": uris["json_path"],
                "html": uris["html_path"],
                "pdf": uris["pdf_path"],
            },
        }
    except ReporterError as exc:
        return {
            "error": {"code": exc.code, "message": str(exc)},
            "json_uri": None,
            "html_uri": None,
            "pdf_uri": None,
            "rules_version": None,
        }
