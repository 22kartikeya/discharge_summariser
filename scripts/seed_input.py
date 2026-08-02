#!/usr/bin/env python3
"""Seed runtime data folders from the immutable documentation starter kit.

Copies:
  documentation/Data/incoming/{doctor_reports,lab_reports,bills}
    → data/input/{doctor_reports,lab_reports,bills}

  documentation/configs/rules.yaml → configs/rules.yaml

Idempotent: safe to run multiple times (overwrites with identical content).

Usage:
  python scripts/seed_input.py
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC_INCOMING = PROJECT_ROOT / "documentation" / "Data" / "incoming"
DOC_RULES = PROJECT_ROOT / "documentation" / "configs" / "rules.yaml"

TYPE_FOLDERS = ("doctor_reports", "lab_reports", "bills")
DEMO_PATIENTS = ("P1019", "P1020", "P1021", "P1022", "P1023", "P1024")


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 of a file (used later as rules_version)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_runtime_dirs(root: Path) -> None:
    for rel in (
        "data/input/doctor_reports",
        "data/input/lab_reports",
        "data/input/bills",
        "data/reports",
        "data/vector_db",
        "data/sessions",
        "data/hitl",
        "configs",
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)


def copy_tree_files(src_dir: Path, dst_dir: Path) -> int:
    """Copy files (not .DS_Store) from src into dst. Returns count copied/updated."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source folder: {src_dir}")
    count = 0
    for item in src_dir.iterdir():
        if not item.is_file():
            continue
        if item.name.startswith(".") or item.name == ".DS_Store":
            continue
        dest = dst_dir / item.name
        shutil.copy2(item, dest)
        count += 1
    return count


def seed(root: Path = PROJECT_ROOT) -> dict:
    ensure_runtime_dirs(root)

    if not DOC_INCOMING.is_dir():
        raise FileNotFoundError(f"Starter kit missing: {DOC_INCOMING}")
    if not DOC_RULES.is_file():
        raise FileNotFoundError(f"rules.yaml missing: {DOC_RULES}")

    copied = {}
    for folder in TYPE_FOLDERS:
        n = copy_tree_files(DOC_INCOMING / folder, root / "data" / "input" / folder)
        copied[folder] = n

    rules_dest = root / "configs" / "rules.yaml"
    shutil.copy2(DOC_RULES, rules_dest)
    rules_hash = sha256_file(rules_dest)

    return {
        "copied": copied,
        "rules_path": str(rules_dest),
        "rules_version": rules_hash,
        "roots_path": str((root / "data" / "input").resolve()),
    }


def verify_demo_patients(root: Path = PROJECT_ROOT) -> list[str]:
    """Return list of missing expected demo artifacts (empty = OK)."""
    missing: list[str] = []
    input_root = root / "data" / "input"
    for patient in DEMO_PATIENTS:
        found_any = False
        for folder in TYPE_FOLDERS:
            matches = list((input_root / folder).glob(f"{patient}*"))
            if matches:
                found_any = True
                break
        if not found_any:
            missing.append(patient)
    return missing


def main() -> int:
    try:
        result = seed()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("Seed complete.")
    for folder, n in result["copied"].items():
        print(f"  {folder}: {n} files")
    print(f"  rules.yaml → {result['rules_path']}")
    print(f"  rules_version (sha256): {result['rules_version']}")
    print(f"  roots path: {result['roots_path']}")

    missing = verify_demo_patients()
    if missing:
        print(f"WARNING: demo patients missing files: {missing}", file=sys.stderr)
        return 2

    print(f"  demo patients OK: {', '.join(DEMO_PATIENTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
