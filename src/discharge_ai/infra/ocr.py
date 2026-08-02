"""OCR helpers — sidecar-first strategy (FA5 / Phase 10).

Order: embedded text → `{file}.ocr.txt` sidecar → optional Tesseract → OCR_UNAVAILABLE.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class OcrError(Exception):
    """Raised when OCR cannot produce text."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def sidecar_path_for(binary: Path) -> Path:
    """Canonical OCR sidecar next to a binary: `file.ext.ocr.txt`."""
    return Path(str(binary) + ".ocr.txt")


def read_sidecar(binary: Path) -> str | None:
    side = sidecar_path_for(binary)
    if side.is_file():
        return side.read_text(encoding="utf-8", errors="replace")
    return None


def run_tesseract(image_path: Path, *, enabled: bool) -> str:
    """Optional Tesseract hook. Default off via `TESSERACT_ENABLED=false`."""
    if not enabled:
        raise OcrError(
            "OCR_UNAVAILABLE",
            f"No OCR sidecar for '{image_path.name}' and Tesseract is disabled "
            "(set TESSERACT_ENABLED=true to attempt live OCR)",
        )
    try:
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OcrError(
            "OCR_UNAVAILABLE",
            "Tesseract enabled but pytesseract/Pillow are not installed",
        ) from exc

    try:
        text = pytesseract.image_to_string(Image.open(image_path))
    except Exception as exc:  # noqa: BLE001 — surface as OCR failure
        raise OcrError(
            "HARVEST_FAILED",
            f"Tesseract failed on '{image_path.name}': {exc}",
        ) from exc

    if not (text or "").strip():
        raise OcrError(
            "OCR_UNAVAILABLE",
            f"Tesseract returned empty text for '{image_path.name}'",
        )
    return text


def extract_pdf_embedded_text(path: Path) -> str:
    """Pull embedded text from a PDF (no OCR)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise OcrError(
            "HARVEST_FAILED",
            "pypdf is required for PDF embedded-text extraction",
        ) from exc

    try:
        reader = PdfReader(str(path))
        parts: list[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts).strip()
    except Exception as exc:  # noqa: BLE001
        raise OcrError(
            "HARVEST_FAILED",
            f"Failed reading PDF '{path.name}': {exc}",
        ) from exc


def resolve_binary_text(
    path: Path,
    *,
    tesseract_enabled: bool,
    prefer_embedded: bool = True,
) -> tuple[str, bool, dict[str, Any]]:
    """Return (text, ocr_used, meta) for image/PDF binaries.

    Strategy:
    1. Optional embedded text (PDF)
    2. Sidecar `.ocr.txt`
    3. Optional Tesseract
    4. Else OCR_UNAVAILABLE
    """
    meta: dict[str, Any] = {
        "path": path.name,
        "bytes": path.stat().st_size if path.is_file() else 0,
        "suffix": path.suffix.lower(),
    }

    if prefer_embedded and path.suffix.lower() == ".pdf":
        embedded = extract_pdf_embedded_text(path)
        if embedded.strip():
            meta["source"] = "embedded_pdf"
            return embedded, False, meta

    sidecar = read_sidecar(path)
    if sidecar is not None and sidecar.strip():
        meta["source"] = "sidecar"
        return sidecar, True, meta

    # Last resort: Tesseract (images primarily; also allowed for scanned PDFs)
    text = run_tesseract(path, enabled=tesseract_enabled)
    meta["source"] = "tesseract"
    return text, True, meta
