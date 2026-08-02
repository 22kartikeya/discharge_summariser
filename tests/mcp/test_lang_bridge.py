"""Phase 11 — Medical Lang Bridge + MCP Sampling (live Bedrock)."""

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
    hint_for_language,
    invoke_chat,
    parse_lang_bridge_response,
    resolve_model_id,
)
from discharge_ai.infra.sampling import bedrock_sampling_handler
from services.mcp_clinical.server import get_mcp
from services.mcp_clinical.tools.lang_bridge import build_lang_bridge_prompt, run_lang_bridge

load_dotenv()


def _live_ready() -> bool:
    return bool(os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"))


pytestmark = pytest.mark.phase11


@pytest.mark.phase11
def test_hint_routing_language():
    assert hint_for_language("en") == HINT_COMMAND_R
    assert hint_for_language("nl") == HINT_NOVA
    assert hint_for_language("hi") == HINT_NOVA
    assert resolve_model_id(HINT_NOVA) == os.getenv(
        "BEDROCK_PRIMARY_MODEL_ID", "amazon.nova-lite-v1:0"
    )
    assert resolve_model_id(HINT_COMMAND_R) == os.getenv(
        "BEDROCK_FALLBACK_MODEL_ID", "cohere.command-r-plus-v1:0"
    )


@pytest.mark.phase11
def test_parse_lang_bridge_response():
    text, conf = parse_lang_bridge_response(
        "TRANSLATION: Patient takes metformin twice daily\nCONFIDENCE: 0.91"
    )
    assert "metformin" in text.lower()
    assert conf == pytest.approx(0.91)


@pytest.mark.phase11
def test_build_prompt_shapes():
    system, user = build_lang_bridge_prompt(
        text="BID metformine",
        task="translate",
        source_language="nl",
    )
    assert "TRANSLATION" in system
    assert "nl" in user
    assert "BID metformine" in user


@pytest.mark.phase11
def test_lang_bridge_with_stub_sample():
    class FakeResult:
        text = "TRANSLATION: Take metformin twice daily\nCONFIDENCE: 0.88"
        history = []

    async def fake_sample(*args, **kwargs):
        assert kwargs.get("model_preferences") == [HINT_NOVA]
        return FakeResult()

    async def _run():
        out = await run_lang_bridge(
            text="Neem metformine BID",
            task="translate",
            source_language="nl",
            sample_fn=fake_sample,
        )
        assert out.get("error") is None
        assert "metformin" in out["text"].lower()
        assert out["confidence"] == pytest.approx(0.88)
        assert out["hint"] == HINT_NOVA

    asyncio.run(_run())


@pytest.mark.phase11
def test_lang_bridge_empty_text():
    async def boom(*args, **kwargs):
        raise AssertionError("should not sample")

    async def _run():
        out = await run_lang_bridge(text="  ", task="translate", sample_fn=boom)
        assert out["error"]["code"] == "LANG_BRIDGE_FAILED"

    asyncio.run(_run())


@pytest.mark.phase11
def test_live_bedrock_invoke_command_r():
    if not _live_ready():
        pytest.fail(
            "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY required. Add Bedrock keys to .env."
        )
    result = invoke_chat(
        "Translate to English. Reply only with: TRANSLATION: Hello\nCONFIDENCE: 0.9\n\nText: Hola",
        model_hint=HINT_COMMAND_R,
    )
    assert "amazon." in result["model_used"] or "cohere." in result["model_used"]
    assert result["text"].strip()


@pytest.mark.phase11
def test_live_bedrock_invoke_nova_lite():
    if not _live_ready():
        pytest.fail(
            "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY required. Add Bedrock keys to .env."
        )
    result = invoke_chat(
        "You are a clinical translator. Translate Dutch to English. "
        "Format:\nTRANSLATION: <text>\nCONFIDENCE: <0-1>\n\n"
        "Text: Patiënt gebruikt metformine twee maal daags.",
        model_hint=HINT_NOVA,
    )
    assert "nova" in result["model_used"]
    body, conf = parse_lang_bridge_response(result["text"])
    assert len(body) > 5
    assert 0.0 <= conf <= 1.0


@pytest.mark.phase11
def test_mcp_lang_bridge_sampling_live():
    """End-to-end: tool uses ctx.sample; client callback hits Bedrock."""
    if not _live_ready():
        pytest.fail(
            "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY required for live Sampling test. "
            "Add Bedrock keys to .env."
        )
    mcp = get_mcp()

    async def _run():
        async with Client(mcp, sampling_handler=bedrock_sampling_handler) as client:
            tools = await client.list_tools()
            assert "medical_lang_bridge" in {t.name for t in tools}

            result = await client.call_tool(
                "medical_lang_bridge",
                {
                    "text": "Patiënt is allergisch voor penicilline.",
                    "task": "translate",
                    "source_language": "nl",
                },
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None, data
            assert data["text"]
            assert "penicillin" in data["text"].lower() or "allerg" in data["text"].lower()
            assert isinstance(data["confidence"], float)
            assert data["hint"] == HINT_NOVA

    asyncio.run(_run())


@pytest.mark.phase11
def test_mcp_lang_bridge_english_hint_command_r():
    if not _live_ready():
        pytest.fail(
            "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY required for live Sampling test. "
            "Add Bedrock keys to .env."
        )
    mcp = get_mcp()

    async def _run():
        async with Client(mcp, sampling_handler=bedrock_sampling_handler) as client:
            result = await client.call_tool(
                "medical_lang_bridge",
                {
                    "text": "Pt to take metformin BID with meals.",
                    "task": "abbreviate",
                    "source_language": "en",
                },
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None, data
            assert data["text"]
            assert data["hint"] == HINT_COMMAND_R
            # BID should be expanded somehow
            assert (
                "twice" in data["text"].lower()
                or "2" in data["text"]
                or "bid" not in data["text"].lower()
            )

    asyncio.run(_run())
