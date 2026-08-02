"""Phase 08 — MCP Roots + Clinical Watcher deep tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastmcp import Client

from services.mcp_clinical.roots import (
    RootsError,
    ensure_under_root,
    pick_primary_root,
    uri_to_path,
)
from services.mcp_clinical.server import get_mcp
from services.mcp_clinical.tools.watcher import (
    list_patient_files,
    reject_raw_path_argument,
    watch_documents,
)


@pytest.fixture
def input_root(project_root: Path) -> Path:
    root = project_root / "data" / "input"
    # Ensure seed exists for watcher tests
    if not (root / "doctor_reports" / "P1019_thomas_wright.txt").exists():
        import importlib.util

        seed_path = project_root / "scripts" / "seed_input.py"
        spec = importlib.util.spec_from_file_location("seed_input", seed_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.seed(project_root)
    return root.resolve()


@pytest.mark.phase8
def test_ensure_under_root_allows_relative_child(input_root: Path):
    p = ensure_under_root("doctor_reports/P1019_thomas_wright.txt", input_root)
    assert p.exists()
    assert p.is_relative_to(input_root)


@pytest.mark.phase8
def test_ensure_under_root_rejects_traversal(input_root: Path):
    with pytest.raises(RootsError) as exc:
        ensure_under_root("../secrets.txt", input_root)
    assert "PATH_TRAVERSAL" in str(exc.value)

    with pytest.raises(RootsError):
        ensure_under_root(input_root.parent / "pyproject.toml", input_root)


@pytest.mark.phase8
def test_reject_raw_path_argument():
    with pytest.raises(RootsError):
        reject_raw_path_argument("/etc/passwd")
    # None / empty is fine (no path provided)
    reject_raw_path_argument(None)


@pytest.mark.phase8
def test_watcher_finds_p1022_png_and_ocr(input_root: Path):
    result = watch_documents(patient_id="P1022", root_paths=[input_root])
    assert result.get("error") is None
    paths = {f["path"] for f in result["files"]}
    assert "doctor_reports/P1022_daan_bakker.png" in paths
    assert "doctor_reports/P1022_daan_bakker.png.ocr.txt" in paths
    assert "lab_reports/P1022_labs.png" in paths
    assert any(f["path"].startswith("bills/P1022") for f in result["files"])

    png = next(f for f in result["files"] if f["path"].endswith("P1022_daan_bakker.png"))
    assert png["doc_type"] == "discharge"
    assert png["ocr_used"] is True  # sidecar exists


@pytest.mark.phase8
def test_watcher_finds_p1019(input_root: Path):
    result = watch_documents(patient_id="P1019", root_paths=[input_root])
    paths = {f["path"] for f in result["files"]}
    assert "doctor_reports/P1019_thomas_wright.txt" in paths
    assert "lab_reports/P1019_labs.txt" in paths
    assert "bills/P1019_bill.json" in paths
    # No absolute paths in DocumentRef.path
    for f in result["files"]:
        assert not f["path"].startswith("/")
        assert ".." not in Path(f["path"]).parts


@pytest.mark.phase8
def test_watcher_lists_all_demo_patients_when_unfiltered(input_root: Path):
    result = watch_documents(patient_id=None, root_paths=[input_root])
    ids = set(result["patient_ids"])
    for pid in ("P1019", "P1020", "P1021", "P1022", "P1023", "P1024"):
        assert pid in ids


@pytest.mark.phase8
def test_watcher_tool_signature_has_no_path_param():
    """FA5: no raw paths as tool parameters."""
    mcp = get_mcp()

    async def _check():
        async with Client(mcp) as client:
            tools = await client.list_tools()
            watcher = next(t for t in tools if t.name == "clinical_watcher")
            props = (watcher.inputSchema or {}).get("properties", {})
            assert "patient_id" in props
            assert "path" not in props
            assert "file_path" not in props
            assert "raw_path" not in props

    asyncio.run(_check())


@pytest.mark.phase8
def test_watcher_via_mcp_client_with_roots(input_root: Path):
    mcp = get_mcp()
    root_uri = input_root.as_uri()

    async def _run():
        async with Client(mcp, roots=[root_uri]) as client:
            result = await client.call_tool("clinical_watcher", {"patient_id": "P1022"})
            assert result.is_error is False
            data = result.data
            assert data["root_uri"] == root_uri or data["root_uri"].endswith("/data/input")
            paths = {f["path"] for f in data["files"]}
            assert any("P1022_daan_bakker.png" in p for p in paths)

    asyncio.run(_run())


@pytest.mark.phase8
def test_uri_and_pick_root(input_root: Path, project_root: Path):
    uri = input_root.as_uri()
    assert uri_to_path(uri) == input_root
    assert pick_primary_root([input_root]) == input_root.resolve()


@pytest.mark.phase8
def test_list_patient_files_confined(input_root: Path):
    files = list_patient_files(input_root, patient_id="P1021")
    assert files
    assert all(f.doc_type.value in {"discharge", "lab", "bill"} for f in files)
