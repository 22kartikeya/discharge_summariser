"""Clinical Watcher tool — discover discharge files inside MCP Roots only.

FA5 rules:
- Tool input is patient_id only (optional) — never raw filesystem paths
- Discover folders via Roots (ctx.list_roots), not hard-coded open paths in agents
- Confine all resolution with Path.relative_to
"""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

from discharge_ai.domain.enums import DocType
from discharge_ai.domain.models import DocumentRef
from services.mcp_clinical.roots import (
    RootsError,
    ensure_under_root,
    pick_primary_root,
    roots_from_mcp_list,
)

TYPE_FOLDERS: dict[str, DocType] = {
    "doctor_reports": DocType.DISCHARGE,
    "lab_reports": DocType.LAB,
    "bills": DocType.BILL,
}


def _guess_mime(path: Path) -> str | None:
    mime, _ = mimetypes.guess_type(str(path))
    return mime


def _ocr_used(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith(".ocr.txt"):
        return True
    # sidecar present next to image/pdf
    sidecar = Path(str(path) + ".ocr.txt")
    return sidecar.exists()


def list_patient_files(
    root: Path,
    patient_id: str | None = None,
) -> list[DocumentRef]:
    """Scan type folders under root; optionally filter by patient_id prefix."""
    root = root.resolve()
    files: list[DocumentRef] = []

    for folder_name, doc_type in TYPE_FOLDERS.items():
        folder = ensure_under_root(folder_name, root)
        if not folder.is_dir():
            continue
        for item in sorted(folder.iterdir()):
            if not item.is_file():
                continue
            if item.name.startswith(".") or item.name == ".DS_Store":
                continue
            if patient_id and not item.name.startswith(patient_id):
                continue
            # Keep path relative to Roots for DocumentRef
            rel = item.resolve().relative_to(root).as_posix()
            files.append(
                DocumentRef(
                    path=rel,
                    doc_type=doc_type,
                    mime=_guess_mime(item),
                    language_hint=None,
                    ocr_used=_ocr_used(item),
                )
            )
    return files


def unique_patient_ids(files: list[DocumentRef]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for f in files:
        # filenames like P1022_daan_bakker.png
        stem = Path(f.path).name
        pid = stem.split("_", 1)[0]
        if pid.startswith("P") and pid not in seen:
            seen.add(pid)
            ids.append(pid)
    return sorted(ids)


def watch_documents(
    *,
    patient_id: str | None = None,
    root_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Core watcher logic (also used by the MCP tool wrapper)."""
    try:
        root = pick_primary_root(root_paths)
        if not root.exists():
            raise RootsError(f"INPUT_EMPTY: root does not exist: {root}")
        files = list_patient_files(root, patient_id=patient_id)
        if patient_id and not files:
            # Not an error — patient simply has no files yet
            pass
        return {
            "patient_ids": unique_patient_ids(files)
            if not patient_id
            else ([patient_id] if files else []),
            "files": [f.model_dump(mode="json") for f in files],
            "root_uri": root.as_uri(),
        }
    except RootsError as exc:
        return {
            "error": {
                "code": "PATH_TRAVERSAL"
                if "PATH_TRAVERSAL" in str(exc)
                else "ROOTS_DENIED"
                if "ROOTS_DENIED" in str(exc)
                else "INPUT_EMPTY",
                "message": str(exc),
            },
            "patient_ids": [],
            "files": [],
            "root_uri": None,
        }


def reject_raw_path_argument(path: str | None) -> None:
    """Explicit guard used in tests / future tools — Watcher must not accept this."""
    if path:
        raise RootsError(
            "PATH_TRAVERSAL: raw filesystem paths are not accepted as tool parameters; "
            "pass patient_id only and discover files via Roots"
        )
