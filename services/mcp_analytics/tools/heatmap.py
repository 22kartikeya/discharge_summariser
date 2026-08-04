"""Risk heatmap artifact generator."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from discharge_ai.infra.config import get_settings
from services.mcp_clinical.tools.reporter import ensure_under_reports, reports_root


def _safe_patient_id(patient_id: str) -> str:
    pid = (patient_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,32}", pid) or ".." in pid:
        raise ValueError(f"Invalid patient_id: {patient_id!r}")
    return pid


def _color(severity: str | None) -> str:
    s = (severity or "").lower()
    if s == "critical":
        return "#b91c1c"
    if s == "warning":
        return "#ca8a04"
    return "#2563eb"


def render_heatmap_svg(patient_id: str, findings: list[dict[str, Any]]) -> str:
    rows = findings or []
    height = max(120, 40 + 28 * max(len(rows), 1))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{height}" '
        f'viewBox="0 0 640 {height}">',
        '<rect width="100%" height="100%" fill="#fafafa"/>',
        f'<text x="16" y="28" font-family="Helvetica,Arial,sans-serif" font-size="16">'
        f"Risk heatmap — {html.escape(patient_id)}</text>",
    ]
    if not rows:
        parts.append(
            '<text x="16" y="64" font-family="Helvetica,Arial,sans-serif" font-size="12">'
            "No findings</text>"
        )
    else:
        for i, f in enumerate(rows):
            y = 50 + i * 28
            color = _color(str(f.get("severity")))
            weight = float(f.get("weight") or 1)
            bar_w = min(400, 40 + weight * 30)
            label = html.escape(str(f.get("rule_id") or f"finding-{i}"))
            parts.append(
                f'<rect x="16" y="{y}" width="{bar_w}" height="18" fill="{color}" rx="3"/>'
            )
            parts.append(
                f'<text x="{24 + bar_w}" y="{y + 13}" '
                f'font-family="Helvetica,Arial,sans-serif" font-size="11">{label}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def generate_risk_heatmap(
    *,
    patient_id: str,
    findings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pid = _safe_patient_id(patient_id)
    root = reports_root()
    root.mkdir(parents=True, exist_ok=True)
    out_dir = ensure_under_reports(root / pid, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = ensure_under_reports(out_dir / f"{pid}_risk_heatmap.svg", root)
    svg = render_heatmap_svg(pid, list(findings or []))
    path.write_text(svg, encoding="utf-8")
    return {
        "heatmap_uri": path.as_uri(),
        "heatmap_path": str(path),
        "patient_id": pid,
        "finding_count": len(findings or []),
    }
