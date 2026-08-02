"""Phase 12 — Rules Engine + MCP Elicitation deep tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult

from discharge_ai.domain import load_case_json
from services.mcp_clinical.server import get_mcp
from services.mcp_clinical.tools.rules_engine import (
    merge_soft_answers,
    run_rules_engine,
    soft_elicit_schema,
)


@pytest.fixture
def p1021(project_root: Path):
    return load_case_json(project_root / "tests" / "fixtures" / "P1021_rohan_gupta.json")


@pytest.fixture
def p1019_complete(project_root: Path):
    return load_case_json(project_root / "tests" / "fixtures" / "P1019_complete.json")


@pytest.fixture
def blocking_case() -> dict[str, Any]:
    return {
        "patient_id": "PX",
        "patient_name": "Missing OK",
        "discharge_diagnosis": ["HTN"],
        "medications": [
            {"name": "Lisinopril", "strength": "10 mg", "frequency": "QD", "route": "ORAL"}
        ],
        # discharge_ok missing → blocking
    }


@pytest.mark.phase12
def test_p1019_complete_no_gaps(p1019_complete):
    async def _run():
        out = await run_rules_engine(
            case=p1019_complete,
            mode="completeness",
            allow_elicit=True,
            elicit_fn=None,
        )
        assert out["status"] == "complete"
        assert out["complete"] is True
        assert out["missing_blocking"] == []
        assert out["missing_soft"] == []
        assert out["discharge_blocked"] is False
        assert out["rules_version"]
        assert len(out["rules_version"]) == 64

    asyncio.run(_run())


@pytest.mark.phase12
def test_p1021_soft_gaps_no_elicit(p1021):
    async def _run():
        out = await run_rules_engine(
            case=p1021,
            allow_elicit=False,
        )
        assert out["status"] == "incomplete_soft"
        assert out["complete"] is False
        assert out["missing_blocking"] == []
        assert "address" in out["missing_soft"]
        assert "follow_up_appointment" in out["missing_soft"]
        assert out["discharge_blocked"] is False
        soft_findings = [f for f in out["findings"] if f["rule_id"] == "completeness_soft"]
        assert len(soft_findings) >= 2
        assert out["elicit_schema"] is not None
        assert out["elicitation_pending"] is True

    asyncio.run(_run())


@pytest.mark.phase12
def test_blocking_skips_elicit_even_if_allowed(blocking_case):
    called = {"n": 0}

    async def boom(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("must not elicit on blocking gaps")

    async def _run():
        out = await run_rules_engine(
            case=blocking_case,
            allow_elicit=True,
            elicit_fn=boom,
        )
        assert out["status"] == "incomplete_blocking"
        assert out["complete"] is False
        assert "discharge_ok" in out["missing_blocking"]
        assert out["discharge_blocked"] is True
        assert called["n"] == 0
        assert out["elicit_result"]["reason"] == "blocking_gaps_present"
        block_findings = [
            f for f in out["findings"] if f["rule_id"] == "completeness_blocking"
        ]
        assert block_findings
        assert all(f["action"] == "Block" for f in block_findings)

    asyncio.run(_run())


@pytest.mark.phase12
def test_accept_merges_soft_fields(p1021):
    async def accept_fn(message, response_type, **kwargs):
        assert "address" in message or "follow_up" in message
        # Return AcceptedElicitation-like via FastMCP ElicitResult
        return ElicitResult(
            action="accept",
            content={
                "address": "12 MG Road, Delhi",
                "follow_up_appointment": "Endocrinology in 30 days",
            },
        )

    # run_rules_engine expects elicit_fn like ctx.elicit which returns AcceptedElicitation
    # with .action and .data — wrap to mimic AcceptedElicitation
    class Accepted:
        action = "accept"
        data = {
            "address": "12 MG Road, Delhi",
            "follow_up_appointment": "Endocrinology in 30 days",
        }

    async def elicit_accept(*args, **kwargs):
        return Accepted()

    async def _run():
        out = await run_rules_engine(
            case=p1021,
            allow_elicit=True,
            elicit_fn=elicit_accept,
        )
        assert out.get("error") is None
        assert out["elicit_result"]["action"] == "accept"
        assert out["status"] == "complete"
        assert out["complete"] is True
        assert out["missing_soft"] == []
        assert out["case"]["address"] == "12 MG Road, Delhi"
        assert "Endocrinology" in out["case"]["follow_up_appointment"]

    asyncio.run(_run())


@pytest.mark.phase12
def test_decline_keeps_soft_gaps(p1021):
    class Declined:
        action = "decline"
        data = None

    async def elicit_decline(*args, **kwargs):
        return Declined()

    async def _run():
        out = await run_rules_engine(
            case=p1021,
            allow_elicit=True,
            elicit_fn=elicit_decline,
        )
        assert out["elicit_result"]["action"] == "decline"
        assert out["status"] == "incomplete_soft"
        assert "address" in out["missing_soft"]
        assert out.get("error") is None

    asyncio.run(_run())


@pytest.mark.phase12
def test_cancel_returns_elicit_cancelled(p1021):
    class Cancelled:
        action = "cancel"
        data = None

    async def elicit_cancel(*args, **kwargs):
        return Cancelled()

    async def _run():
        out = await run_rules_engine(
            case=p1021,
            allow_elicit=True,
            elicit_fn=elicit_cancel,
        )
        assert out["error"]["code"] == "ELICIT_CANCELLED"
        assert out["elicit_result"]["action"] == "cancel"
        assert out["complete"] is False

    asyncio.run(_run())


@pytest.mark.phase12
def test_merge_soft_answers_helper(p1021):
    merged = merge_soft_answers(
        p1021,
        {"address": "X", "follow_up_appointment": "Y", "ignored_empty": ""},
    )
    assert merged.address == "X"
    assert merged.follow_up_appointment == "Y"


@pytest.mark.phase12
def test_soft_elicit_schema_contains_fields():
    schema = soft_elicit_schema(["address", "follow_up_appointment"])
    props = schema.get("properties") or {}
    assert "address" in props
    assert "follow_up_appointment" in props


@pytest.mark.phase12
def test_mcp_elicit_accept_integration(p1021):
    mcp = get_mcp()
    case_dict = p1021.model_dump(mode="json")

    async def handler(message, response_type, params, context):
        assert "address" in message or "follow_up" in message.lower()
        return {
            "address": "Clinic Road 9",
            "follow_up_appointment": "PCP in 14 days",
        }

    async def _run():
        async with Client(mcp, elicitation_handler=handler) as client:
            tools = await client.list_tools()
            assert "clinical_rules_engine" in {t.name for t in tools}

            result = await client.call_tool(
                "clinical_rules_engine",
                {
                    "case": case_dict,
                    "mode": "completeness",
                    "allow_elicit": True,
                },
            )
            assert result.is_error is False
            data = result.data
            assert data.get("error") is None, data
            assert data["elicit_result"]["action"] == "accept"
            assert data["complete"] is True
            assert data["case"]["address"] == "Clinic Road 9"

    asyncio.run(_run())


@pytest.mark.phase12
def test_mcp_elicit_cancel_integration(p1021):
    mcp = get_mcp()
    case_dict = p1021.model_dump(mode="json")

    async def handler(message, response_type, params, context):
        return ElicitResult(action="cancel", content=None)

    async def _run():
        async with Client(mcp, elicitation_handler=handler) as client:
            result = await client.call_tool(
                "clinical_rules_engine",
                {"case": case_dict, "allow_elicit": True},
            )
            data = result.data
            assert data["error"]["code"] == "ELICIT_CANCELLED"

    asyncio.run(_run())


@pytest.mark.phase12
def test_mcp_elicit_decline_integration(p1021):
    mcp = get_mcp()
    case_dict = p1021.model_dump(mode="json")

    async def handler(message, response_type, params, context):
        return ElicitResult(action="decline", content=None)

    async def _run():
        async with Client(mcp, elicitation_handler=handler) as client:
            result = await client.call_tool(
                "clinical_rules_engine",
                {"case": case_dict, "allow_elicit": True},
            )
            data = result.data
            assert data.get("error") is None
            assert data["elicit_result"]["action"] == "decline"
            assert data["status"] == "incomplete_soft"
            assert "address" in data["missing_soft"]

    asyncio.run(_run())
