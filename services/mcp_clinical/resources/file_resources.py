"""Resolve patient discharge/lab text files under data/input for MCP Resources."""

from __future__ import annotations

from pathlib import Path

from discharge_ai.infra.config import get_settings
from services.mcp_clinical.roots import ensure_under_root, pick_primary_root


def _input_root() -> Path:
    return pick_primary_root()


def _preferred_text_file(matches: list[Path]) -> Path | None:
    """Prefer readable text/json/ocr over binary images/pdfs."""
    if not matches:
        return None
    priority_suffixes = (
        ".ocr.txt",
        ".txt",
        ".json",
        ".md",
        ".html",
    )
    for suffix in priority_suffixes:
        for path in matches:
            if path.name.endswith(suffix) or path.suffix == suffix:
                return path
    # Fall back to any file (may be binary — return a note)
    return matches[0]


def find_patient_doc(folder: str, patient_id: str) -> Path | None:
    root = _input_root()
    folder_path = ensure_under_root(folder, root)
    if not folder_path.is_dir():
        return None
    matches = sorted(
        p
        for p in folder_path.iterdir()
        if p.is_file() and p.name.startswith(patient_id) and not p.name.startswith(".")
    )
    return _preferred_text_file(matches)


def read_patient_text(folder: str, patient_id: str, label: str) -> str:
    path = find_patient_doc(folder, patient_id)
    if path is None:
        return f"[No {label} found for patient_id={patient_id}]"
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        rel = path.relative_to(_input_root()).as_posix()
        return (
            f"[Binary file present for {label}: {rel}. "
            f"Use Harvester/OCR in a later phase to extract text.]"
        )


def discharge_report_text(patient_id: str) -> str:
    return read_patient_text("doctor_reports", patient_id, "discharge report")


def lab_report_text(patient_id: str) -> str:
    return read_patient_text("lab_reports", patient_id, "lab report")


def report_template_html() -> str:
    settings = get_settings()
    path = settings.abs_path("configs/templates/discharge_report.html")
    if not path.exists():
        return (
            "<!DOCTYPE html><html><body>"
            "<h1>Discharge Audit Report</h1>"
            "<p>Template missing — create configs/templates/discharge_report.html</p>"
            "</body></html>"
        )
    return path.read_text(encoding="utf-8")
