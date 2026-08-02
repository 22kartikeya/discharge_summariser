"""Phase 10 — Clinical Data Harvester deep tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastmcp import Client

from discharge_ai.infra.config import get_settings
from services.mcp_clinical.server import get_mcp
from services.mcp_clinical.tools.harvester import harvest_document


@pytest.fixture
def input_root(project_root: Path) -> Path:
    root = project_root / "data" / "input"
    if not (root / "doctor_reports" / "P1019_thomas_wright.txt").exists():
        import importlib.util

        seed_path = project_root / "scripts" / "seed_input.py"
        spec = importlib.util.spec_from_file_location("seed_input", seed_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.seed(project_root)
    return root.resolve()


@pytest.mark.phase10
def test_harvest_p1019_txt(input_root: Path):
    result = harvest_document(
        path_under_root="doctor_reports/P1019_thomas_wright.txt",
        doc_type="discharge",
    )
    assert result.get("error") is None
    assert result["ocr_used"] is False
    assert result["text"] and len(result["text"].strip()) > 50
    assert "P1019" in result["text"] or "Thomas" in result["text"]


@pytest.mark.phase10
def test_harvest_p1021_json(input_root: Path):
    result = harvest_document(
        path_under_root="doctor_reports/P1021_rohan_gupta.json",
        doc_type="discharge",
    )
    assert result.get("error") is None
    assert result["ocr_used"] is False
    assert "P1021" in result["text"] or "Rohan" in result["text"]
    assert result["tables"]  # medications list surfaced
    assert any(t["name"] == "medications" for t in result["tables"])


@pytest.mark.phase10
def test_harvest_p1020_pdf_embedded(input_root: Path):
    result = harvest_document(
        path_under_root="doctor_reports/P1020_diego_morales.pdf",
        doc_type="discharge",
    )
    assert result.get("error") is None
    # Embedded text preferred over sidecar → ocr_used False
    assert result["ocr_used"] is False
    assert "Diego" in result["text"] or "RESUMEN" in result["text"] or "Paciente" in result["text"]
    assert result["images_meta"]
    assert result["images_meta"][0]["source"] == "embedded_pdf"


@pytest.mark.phase10
def test_harvest_p1022_png_via_sidecar(input_root: Path):
    result = harvest_document(
        path_under_root="doctor_reports/P1022_daan_bakker.png",
        doc_type="discharge",
    )
    assert result.get("error") is None
    assert result["ocr_used"] is True
    assert result["text"] and len(result["text"].strip()) > 20
    assert result["images_meta"][0]["source"] == "sidecar"


@pytest.mark.phase10
def test_harvest_lab_p1022_png_sidecar(input_root: Path):
    result = harvest_document(
        path_under_root="lab_reports/P1022_labs.png",
        doc_type="lab",
    )
    assert result.get("error") is None
    assert result["ocr_used"] is True
    assert len(result["text"].strip()) > 10


@pytest.mark.phase10
def test_missing_sidecar_tesseract_off_returns_ocr_unavailable(
    input_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Point Roots at a temp folder with a lone PNG (no sidecar)
    doctor = tmp_path / "doctor_reports"
    doctor.mkdir()
    lone = doctor / "P9990_orphan.png"
    lone.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    monkeypatch.setenv("TESSERACT_ENABLED", "false")
    get_settings.cache_clear()

    # Override configured data_input via monkeypatch on settings paths
    from discharge_ai.infra import config as cfg

    settings = cfg.get_settings()
    monkeypatch.setattr(settings.paths, "data_input", str(tmp_path))
    # Also clear roots default by patching default_roots_path consumers via root_paths
    result = harvest_document(
        path_under_root="doctor_reports/P9990_orphan.png",
        doc_type="discharge",
        root_paths=[tmp_path],
    )
    assert result["error"]["code"] == "OCR_UNAVAILABLE"
    assert result["text"] is None
    get_settings.cache_clear()


@pytest.mark.phase10
def test_path_traversal_rejected(input_root: Path):
    result = harvest_document(
        path_under_root="../README.md",
        doc_type="discharge",
    )
    assert result["error"]["code"] == "PATH_TRAVERSAL"


@pytest.mark.phase10
def test_absolute_path_rejected(input_root: Path):
    result = harvest_document(
        path_under_root="/etc/passwd",
        doc_type="lab",
    )
    assert result["error"]["code"] == "PATH_TRAVERSAL"


@pytest.mark.phase10
def test_unsupported_doc_type(input_root: Path):
    result = harvest_document(
        path_under_root="doctor_reports/P1019_thomas_wright.txt",
        doc_type="prescription",
    )
    assert result["error"]["code"] == "UNSUPPORTED_FORMAT"


@pytest.mark.phase10
def test_mcp_tool_harvest_p1019(input_root: Path):
    mcp = get_mcp()
    root_uri = input_root.as_uri()

    async def _run():
        async with Client(mcp, roots=[root_uri]) as client:
            tools = await client.list_tools()
            names = {t.name for t in tools}
            assert "clinical_data_harvester" in names

            result = await client.call_tool(
                "clinical_data_harvester",
                {
                    "path_under_root": "doctor_reports/P1019_thomas_wright.txt",
                    "doc_type": "discharge",
                },
            )
            assert result.is_error is False
            payload = result.data
            assert payload["ocr_used"] is False
            assert payload["text"]
            assert payload.get("error") is None

    asyncio.run(_run())
