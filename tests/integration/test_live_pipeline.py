"""Deep live integration — real seed files + live AWS Bedrock (no LLM mocks).

Requires `.env` with:
  LLM_MODE=live
  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
  BEDROCK_PRIMARY_MODEL_ID=amazon.nova-lite-v1:0
  BEDROCK_FALLBACK_MODEL_ID=cohere.command-r-plus-v1:0
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastmcp import Client

from discharge_ai.infra.llm import (
    HINT_COMMAND_R,
    HINT_NOVA,
    clear_llm_cache,
    get_embeddings,
    invoke_chat,
    parse_lang_bridge_response,
)
from discharge_ai.infra.sampling import bedrock_sampling_handler
from services.mcp_clinical.server import get_mcp
from services.mcp_clinical.tools.harvester import harvest_document
from services.mcp_clinical.tools.watcher import watch_documents

load_dotenv()

pytestmark = pytest.mark.live


def _require_live_bedrock() -> None:
    mode = (os.getenv("LLM_MODE") or "").strip().lower()
    if mode and mode != "live":
        pytest.fail(
            f"LLM_MODE={mode!r} but live pipeline tests require LLM_MODE=live. "
            "Set LLM_MODE=live in .env to run real Bedrock calls."
        )
    if not os.getenv("AWS_ACCESS_KEY_ID") or not os.getenv("AWS_SECRET_ACCESS_KEY"):
        pytest.fail(
            "Live Bedrock tests need AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env. "
            "Provide Bedrock-capable AWS keys (Nova Lite + Command R+)."
        )


@pytest.fixture(autouse=True)
def _live_env():
    _require_live_bedrock()
    clear_llm_cache()
    yield
    clear_llm_cache()


@pytest.fixture
def input_root(project_root: Path) -> Path:
    root = project_root / "data" / "input"
    assert (root / "doctor_reports" / "P1022_daan_bakker.png.ocr.txt").exists()
    assert (root / "doctor_reports" / "P1021_rohan_gupta.json").exists()
    return root.resolve()


@pytest.mark.live
def test_live_both_bedrock_models_respond():
    nova = invoke_chat(
        "Reply with exactly this format:\nTRANSLATION: ok-nova\nCONFIDENCE: 0.95",
        model_hint=HINT_NOVA,
    )
    assert "nova-lite" in nova["model_used"]
    assert nova["text"].strip()

    cmd = invoke_chat(
        "Reply with exactly this format:\nTRANSLATION: ok-command\nCONFIDENCE: 0.95",
        model_hint=HINT_COMMAND_R,
    )
    assert "command-r-plus" in cmd["model_used"]
    assert cmd["text"].strip()


@pytest.mark.live
def test_live_embeddings_cohere_bedrock():
    emb = get_embeddings()
    vectors = emb.embed_documents(["metformin 500 mg twice daily"])
    assert len(vectors) == 1
    assert len(vectors[0]) > 10
    assert all(isinstance(x, float) for x in vectors[0][:5])


@pytest.mark.live
def test_live_chain_watcher_harvest_translate_p1022_dutch(input_root: Path):
    """Simulate early Extract path: discover → harvest OCR → translate via Sampling."""
    watched = watch_documents(patient_id="P1022", root_paths=[input_root])
    assert watched.get("error") is None
    paths = {f["path"] for f in watched["files"]}
    discharge_png = "doctor_reports/P1022_daan_bakker.png"
    assert discharge_png in paths

    harvested = harvest_document(
        path_under_root=discharge_png,
        doc_type="discharge",
        root_paths=[input_root],
    )
    assert harvested.get("error") is None
    assert harvested["ocr_used"] is True
    assert "P1022" in harvested["text"] or "Bakker" in harvested["text"]
    assert "Penicilline" in harvested["text"] or "penicilline" in harvested["text"].lower()

    # Use a focused clinical snippet (full letter is long / costly)
    snippet = (
        "Patiëntnummer: P1022\n"
        "ALLERGIEËN\n- Penicilline (gedocumenteerde huiduitslag)\n"
        "ONTSLAGRECEPTEN\n1 | Amoxicilline | 500 mg | 1 tablet | TID\n"
    )

    mcp = get_mcp()

    async def _run():
        async with Client(mcp, sampling_handler=bedrock_sampling_handler) as client:
            result = await client.call_tool(
                "medical_lang_bridge",
                {
                    "text": snippet,
                    "task": "translate",
                    "source_language": "nl",
                },
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None, data
            assert data["hint"] == HINT_NOVA
            assert isinstance(data["confidence"], float)
            text_l = data["text"].lower()
            # Real model must preserve clinical meaning
            assert "penicillin" in text_l or "allerg" in text_l
            assert "amoxicillin" in text_l or "amoxicill" in text_l
            return data

    data = asyncio.run(_run())
    assert len(data["text"]) > 20


@pytest.mark.live
def test_live_chain_harvest_translate_p1021_hindi(input_root: Path):
    harvested = harvest_document(
        path_under_root="doctor_reports/P1021_rohan_gupta.json",
        doc_type="discharge",
        root_paths=[input_root],
    )
    assert harvested.get("error") is None
    assert harvested["ocr_used"] is False
    assert "P1021" in harvested["text"]

    # Hindi diagnosis lines from seed JSON
    snippet = (
        "मरीज: Rohan Gupta (P1021)\n"
        "निदान: टाइप 2 डायबिटीज मेलिटस (E11.9), उच्च रक्तचाप (I10)\n"
        "दवा: Metformin 500 mg"
    )

    mcp = get_mcp()

    async def _run():
        async with Client(mcp, sampling_handler=bedrock_sampling_handler) as client:
            result = await client.call_tool(
                "medical_lang_bridge",
                {
                    "text": snippet,
                    "task": "translate",
                    "source_language": "hi",
                },
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None, data
            assert data["hint"] == HINT_NOVA
            text_l = data["text"].lower()
            assert "diabetes" in text_l or "diabet" in text_l or "e11" in text_l
            assert "metformin" in text_l
            return data

    data = asyncio.run(_run())
    assert 0.0 <= data["confidence"] <= 1.0


@pytest.mark.live
def test_live_english_abbreviation_via_command_r():
    mcp = get_mcp()

    async def _run():
        async with Client(mcp, sampling_handler=bedrock_sampling_handler) as client:
            result = await client.call_tool(
                "medical_lang_bridge",
                {
                    "text": "Start amoxicillin 500 mg PO TID x 7 days. Check CBC qAM.",
                    "task": "abbreviate",
                    "source_language": "en",
                },
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None, data
            assert data["hint"] == HINT_COMMAND_R
            text_l = data["text"].lower()
            # Should expand at least one abbreviation
            assert (
                "three times" in text_l
                or "oral" in text_l
                or "by mouth" in text_l
                or "every morning" in text_l
                or "complete blood" in text_l
            )
            return data

    asyncio.run(_run())


@pytest.mark.live
def test_live_mcp_resources_then_lang_bridge_p1019():
    """Read discharge resource, then normalize English abbreviations live."""
    mcp = get_mcp()

    async def _run():
        async with Client(
            mcp,
            sampling_handler=bedrock_sampling_handler,
        ) as client:
            discharge = await client.read_resource("resource://discharge-report/P1019")
            # content list → text
            raw = ""
            contents = discharge if isinstance(discharge, list) else [discharge]
            for item in contents:
                raw += getattr(item, "text", None) or str(item)

            assert "P1019" in raw or "Thomas" in raw or len(raw) > 40

            # Take a short med-line style prompt from English text
            result = await client.call_tool(
                "medical_lang_bridge",
                {
                    "text": "Pt with T2DM on metformin BID. F/U PCP in 2 wks.",
                    "task": "abbreviate",
                    "source_language": "en",
                },
            )
            data = result.data
            assert data.get("error") is None, data
            assert "twice" in data["text"].lower() or "day" in data["text"].lower()

    asyncio.run(_run())


@pytest.mark.live
def test_live_parse_roundtrip_from_real_model():
    raw = invoke_chat(
        "Translate Dutch clinical text to English. Use EXACT format:\n"
        "TRANSLATION: <english>\nCONFIDENCE: <0.0-1.0>\n\n"
        "Text: Patiënt heeft koorts en hoest.",
        model_hint=HINT_NOVA,
    )["text"]
    text, conf = parse_lang_bridge_response(raw)
    assert len(text) > 3
    assert 0.0 <= conf <= 1.0
    assert "fever" in text.lower() or "cough" in text.lower() or "koorts" not in text.lower()
