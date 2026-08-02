"""Clinical Data Harvester — extract text from documents under MCP Roots.

Contract (FA5):
  Input:  { path_under_root, doc_type }
  Output: { text, tables?, images_meta?, ocr_used } | { error }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from discharge_ai.domain.enums import DocType
from discharge_ai.infra.config import get_settings
from discharge_ai.infra.ocr import OcrError, resolve_binary_text
from services.mcp_clinical.roots import RootsError, ensure_under_root, pick_primary_root

TEXT_SUFFIXES = {".txt", ".md", ".html", ".csv"}
JSON_SUFFIXES = {".json"}
PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
OCR_SIDECAR_SUFFIX = ".ocr.txt"

VALID_DOC_TYPES = {d.value for d in DocType}


def _error(code: str, message: str) -> dict[str, Any]:
    return {
        "error": {"code": code, "message": message},
        "text": None,
        "tables": None,
        "images_meta": None,
        "ocr_used": False,
    }


def _ok(
    text: str,
    *,
    ocr_used: bool,
    tables: list[Any] | None = None,
    images_meta: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "text": text,
        "tables": tables,
        "images_meta": images_meta,
        "ocr_used": ocr_used,
    }


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _harvest_json(path: Path) -> dict[str, Any]:
    raw = _read_text_file(path)
    tables: list[Any] | None = None
    try:
        data = json.loads(raw)
        # Surface common clinical list fields as optional tables
        tables = []
        if isinstance(data, dict):
            for key in ("medications", "labs", "line_items", "charges", "diagnoses"):
                if isinstance(data.get(key), list) and data[key]:
                    tables.append({"name": key, "rows": data[key]})
        if not tables:
            tables = None
        text = json.dumps(data, ensure_ascii=False, indent=2)
    except json.JSONDecodeError:
        text = raw
    return _ok(text, ocr_used=False, tables=tables)


def harvest_document(
    *,
    path_under_root: str,
    doc_type: str,
    root_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Core harvester logic (also used by the MCP tool wrapper)."""
    if not path_under_root or not str(path_under_root).strip():
        return _error("HARVEST_FAILED", "path_under_root is required")

    doc_type_norm = (doc_type or "").strip().lower()
    if doc_type_norm not in VALID_DOC_TYPES:
        return _error(
            "UNSUPPORTED_FORMAT",
            f"doc_type must be one of {sorted(VALID_DOC_TYPES)}; got '{doc_type}'",
        )

    # Reject absolute / traversal-looking inputs early (still double-checked by Roots)
    candidate = path_under_root.strip()
    if candidate.startswith("/") or candidate.startswith("~") or ".." in Path(candidate).parts:
        return _error(
            "PATH_TRAVERSAL",
            f"path_under_root must be relative under Roots (got '{path_under_root}')",
        )

    try:
        root = pick_primary_root(root_paths)
        path = ensure_under_root(candidate, root)
    except RootsError as exc:
        code = "PATH_TRAVERSAL" if "PATH_TRAVERSAL" in str(exc) else "ROOTS_DENIED"
        return _error(code, str(exc))

    if not path.is_file():
        return _error("HARVEST_FAILED", f"File not found under Roots: {candidate}")

    name_lower = path.name.lower()
    suffix = path.suffix.lower()
    settings = get_settings()
    tesseract_enabled = bool(settings.ocr.tesseract_enabled)

    try:
        # Sidecar file itself is plain text (ocr already done)
        if name_lower.endswith(OCR_SIDECAR_SUFFIX):
            return _ok(_read_text_file(path), ocr_used=True)

        if suffix in TEXT_SUFFIXES:
            return _ok(_read_text_file(path), ocr_used=False)

        if suffix in JSON_SUFFIXES:
            return _harvest_json(path)

        if suffix in PDF_SUFFIXES:
            text, ocr_used, meta = resolve_binary_text(
                path,
                tesseract_enabled=tesseract_enabled,
                prefer_embedded=True,
            )
            return _ok(text, ocr_used=ocr_used, images_meta=[meta])

        if suffix in IMAGE_SUFFIXES:
            text, ocr_used, meta = resolve_binary_text(
                path,
                tesseract_enabled=tesseract_enabled,
                prefer_embedded=False,
            )
            return _ok(text, ocr_used=ocr_used, images_meta=[meta])

        return _error(
            "UNSUPPORTED_FORMAT",
            f"Unsupported file type '{suffix or path.name}' for harvest",
        )
    except OcrError as exc:
        return _error(exc.code, str(exc))
    except OSError as exc:
        return _error("HARVEST_FAILED", f"I/O error reading '{candidate}': {exc}")
