"""Phase 09 — MCP Resources + Prompts deep tests (FA5 Tables 1 & 2)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastmcp import Client

from services.mcp_clinical.prompts.loader import TABLE2_PROMPT_NAMES, render_prompt
from services.mcp_clinical.resources.rules_resources import (
    abbreviations_text,
    clear_rules_cache,
    completeness_rules_text,
    cross_validation_rules_text,
)
from services.mcp_clinical.server import get_mcp

TABLE1_STATIC_URIS = {
    "resource://clinical-rules/completeness",
    "resource://clinical-rules/cross-validation",
    "resource://report-template/html",
    "resource://medical-abbreviations",
}

TABLE1_TEMPLATES = {
    "resource://discharge-report/{patient_id}",
    "resource://lab-report/{patient_id}",
}


@pytest.fixture(autouse=True)
def _ensure_seed(project_root: Path):
    clear_rules_cache()
    if not (project_root / "configs" / "rules.yaml").exists():
        import importlib.util

        path = project_root / "scripts" / "seed_input.py"
        spec = importlib.util.spec_from_file_location("seed_input", path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.seed(project_root)


def _resource_text(contents) -> str:
    if isinstance(contents, list):
        parts = []
        for item in contents:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(text)
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(contents)


@pytest.mark.phase9
def test_local_rules_slices_non_empty():
    assert "mandatory_clinical_fields" in completeness_rules_text()
    assert "risk_scoring_matrix" in cross_validation_rules_text()
    assert "BID" in abbreviations_text() or "twice daily" in abbreviations_text()


@pytest.mark.phase9
def test_list_all_table1_resources_and_templates():
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            resources = await client.list_resources()
            uris = {str(r.uri) for r in resources}
            assert TABLE1_STATIC_URIS.issubset(uris)

            templates = await client.list_resource_templates()
            template_uris = {t.uriTemplate for t in templates}
            assert TABLE1_TEMPLATES.issubset(template_uris)

    asyncio.run(_run())


@pytest.mark.phase9
def test_read_static_resources():
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            completeness = _resource_text(
                await client.read_resource("resource://clinical-rules/completeness")
            )
            assert "patient_id" in completeness
            assert "medications" in completeness

            cross = _resource_text(
                await client.read_resource("resource://clinical-rules/cross-validation")
            )
            assert "allergy" in cross.lower() or "risk_scoring_matrix" in cross

            abbrev = _resource_text(
                await client.read_resource("resource://medical-abbreviations")
            )
            assert "BID" in abbrev

            html = _resource_text(
                await client.read_resource("resource://report-template/html")
            )
            assert "<html" in html.lower()
            assert "Discharge Audit Report" in html

    asyncio.run(_run())


@pytest.mark.phase9
def test_read_patient_discharge_and_lab_p1019(project_root: Path):
    assert (
        project_root / "data/input/doctor_reports/P1019_thomas_wright.txt"
    ).exists()
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            discharge = _resource_text(
                await client.read_resource("resource://discharge-report/P1019")
            )
            assert len(discharge.strip()) > 20
            assert "P1019" in discharge or "Thomas" in discharge or "Wright" in discharge

            labs = _resource_text(
                await client.read_resource("resource://lab-report/P1019")
            )
            assert len(labs.strip()) > 10

    asyncio.run(_run())


@pytest.mark.phase9
def test_list_all_table2_prompts():
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            prompts = await client.list_prompts()
            names = {p.name for p in prompts}
            assert set(TABLE2_PROMPT_NAMES).issubset(names)

    asyncio.run(_run())


@pytest.mark.phase9
def test_get_each_table2_prompt_renders_params():
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            extraction = await client.get_prompt(
                "discharge-extraction-prompt",
                {"language": "hi", "doc_types": "discharge,lab"},
            )
            text = extraction.messages[0].content.text
            assert "hi" in text
            assert "discharge,lab" in text

            ehr = await client.get_prompt(
                "ehr-cross-validation-prompt", {"patient_id": "P1022"}
            )
            assert "P1022" in ehr.messages[0].content.text

            abbrev = await client.get_prompt(
                "abbreviation-normalization-prompt",
                {"source_language": "nl"},
            )
            assert "nl" in abbrev.messages[0].content.text

            summary = await client.get_prompt(
                "summary-generation-prompt",
                {"risk_level": "High", "audience": "patient"},
            )
            body = summary.messages[0].content.text
            assert "High" in body
            assert "patient" in body

            rag = await client.get_prompt(
                "rag-answer-prompt", {"context_length": "1500"}
            )
            rag_text = rag.messages[0].content.text
            assert "1500" in rag_text
            assert "I don't know" in rag_text

    asyncio.run(_run())


@pytest.mark.phase9
def test_render_prompt_helper_matches_yaml():
    text = render_prompt(
        "rag-answer-prompt",
        context_length="999",
    )
    assert "999" in text
    assert "not available in the patient records" in text


@pytest.mark.phase9
def test_unknown_patient_resource_returns_message_not_crash():
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            text = _resource_text(
                await client.read_resource("resource://discharge-report/P9999")
            )
            assert "No discharge report found" in text or "P9999" in text

    asyncio.run(_run())
