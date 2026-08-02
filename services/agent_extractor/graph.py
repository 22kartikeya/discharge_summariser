"""LangGraph Clinical Extractor — harvest docs + MCP prompt → ClinicalCase."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from discharge_ai.domain.canonicalize import canonicalize_case
from discharge_ai.infra.config import get_settings
from discharge_ai.infra.llm import HINT_COMMAND_R, HINT_NOVA, invoke_chat
from services.agent_extractor.parsers import (
    merge_case_dicts,
    parse_labeled_discharge,
    try_parse_json_case,
)
from services.mcp_clinical.server import get_mcp


class ExtractorState(TypedDict, total=False):
    trace_id: str
    patient_id: str
    files: list[dict[str, Any]]
    harvested: dict[str, str]
    prompt: str
    case: dict[str, Any] | None
    warnings: list[str]
    error: dict[str, Any] | None


def _doc_types_from_files(files: list[dict[str, Any]]) -> str:
    types = sorted({str(f.get("doc_type") or "discharge") for f in files})
    return ",".join(types) if types else "discharge,lab,bill"


def _language_hint(files: list[dict[str, Any]], patient_id: str) -> str:
    for f in files:
        hint = f.get("language_hint")
        if hint:
            return str(hint)
    # Heuristic from known demo patients
    if patient_id == "P1021":
        return "hi"
    if patient_id == "P1022":
        return "nl"
    if patient_id == "P1020":
        return "es"
    return "en"


def _should_skip_path(path: str, all_paths: set[str]) -> bool:
    """Skip OCR sidecar when the binary is already listed."""
    if path.endswith(".ocr.txt"):
        binary = path[: -len(".ocr.txt")]
        if binary in all_paths:
            return True
    return False


async def _mcp_get_prompt(language: str, doc_types: str) -> str:
    from fastmcp import Client

    mcp = get_mcp()
    async with Client(mcp) as client:
        result = await client.get_prompt(
            "discharge-extraction-prompt",
            {"language": language, "doc_types": doc_types},
        )
        msg = result.messages[0].content
        return getattr(msg, "text", None) or str(msg)


async def _mcp_harvest(path: str, doc_type: str) -> dict[str, Any]:
    from fastmcp import Client

    mcp = get_mcp()
    settings = get_settings()
    async with Client(mcp, roots=[settings.roots_uri]) as client:
        result = await client.call_tool(
            "clinical_data_harvester",
            {"path_under_root": path, "doc_type": doc_type},
        )
        return result.data if isinstance(result.data, dict) else {"error": {"message": str(result)}}


def node_load_prompt(state: ExtractorState) -> ExtractorState:
    files = list(state.get("files") or [])
    patient_id = state.get("patient_id") or ""
    language = _language_hint(files, patient_id)
    doc_types = _doc_types_from_files(files)
    try:
        prompt = asyncio.run(_mcp_get_prompt(language, doc_types))
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "PROMPT_LOAD_FAILED",
                "message": str(exc),
                "retryable": False,
            },
            "warnings": list(state.get("warnings") or []) + [f"prompt: {exc}"],
        }
    return {**state, "prompt": prompt, "warnings": list(state.get("warnings") or [])}


def node_harvest_each(state: ExtractorState) -> ExtractorState:
    if state.get("error"):
        return state
    files = list(state.get("files") or [])
    all_paths = {str(f.get("path") or "") for f in files}
    harvested: dict[str, str] = dict(state.get("harvested") or {})
    warnings = list(state.get("warnings") or [])

    for f in files:
        path = str(f.get("path") or "")
        doc_type = str(f.get("doc_type") or "discharge")
        if not path or _should_skip_path(path, all_paths):
            continue
        try:
            result = asyncio.run(_mcp_harvest(path, doc_type))
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"harvest {path}: {exc}")
            continue
        if result.get("error"):
            err = result["error"]
            code = err.get("code") if isinstance(err, dict) else "HARVEST_FAILED"
            if code in {"UNSUPPORTED_FORMAT", "OCR_UNAVAILABLE", "HARVEST_FAILED"}:
                warnings.append(f"{path}: {err}")
                # Continue other files; set error only if nothing harvested later
                continue
            return {
                **state,
                "harvested": harvested,
                "warnings": warnings,
                "error": {
                    "code": str(code),
                    "message": str(err.get("message") if isinstance(err, dict) else err),
                    "retryable": False,
                },
            }
        text = result.get("text") or ""
        if not text.strip():
            warnings.append(f"{path}: empty harvest")
            continue
        key = f"{doc_type}:{path}"
        harvested[key] = text

    if not harvested:
        return {
            **state,
            "harvested": harvested,
            "warnings": warnings,
            "error": {
                "code": "HARVEST_FAILED",
                "message": "No documents could be harvested",
                "retryable": False,
            },
        }
    return {**state, "harvested": harvested, "warnings": warnings}


def _llm_extract_json(prompt: str, blob: str, language: str) -> dict[str, Any] | None:
    settings = get_settings()
    if settings.llm.mode != "live":
        return None
    hint = HINT_NOVA if language not in {"", "en", "eng", "english"} else HINT_COMMAND_R
    user = (
        f"{prompt}\n\n"
        "Return ONLY valid JSON for a clinical discharge case with keys like "
        "patient_id, patient_name, age, gender, address, admission_date, discharge_date, "
        "ward, bed_no, attending_physician, consulting_doctors, discharge_diagnosis, "
        "allergies, medications (list of objects with name/strength/frequency/route), "
        "follow_up_appointment, discharge_instructions, discharge_ok (boolean).\n\n"
        f"DOCUMENT TEXT:\n{blob[:12000]}"
    )
    try:
        raw = invoke_chat(user, model_hint=hint)["text"]
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return None
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def node_llm_extract(state: ExtractorState) -> ExtractorState:
    if state.get("error"):
        return state
    harvested = dict(state.get("harvested") or {})
    warnings = list(state.get("warnings") or [])
    prompt = state.get("prompt") or ""
    patient_id = state.get("patient_id") or ""
    language = _language_hint(list(state.get("files") or []), patient_id)

    parts: list[dict[str, Any]] = []
    combined_text_chunks: list[str] = []

    for key, text in harvested.items():
        combined_text_chunks.append(f"### {key}\n{text}")
        as_json = try_parse_json_case(text)
        if as_json:
            parts.append(as_json)
            continue
        labeled = parse_labeled_discharge(text)
        if labeled.get("patient_id") or labeled.get("medications"):
            parts.append(labeled)

    has_core = any(
        (p.get("patient_id") and p.get("medications")) for p in parts if isinstance(p, dict)
    )
    # Live LLM only when structured/heuristic extract is incomplete (e.g. raw OCR)
    if not has_core:
        llm_part = _llm_extract_json(
            prompt, "\n\n".join(combined_text_chunks), language
        )
        if llm_part:
            parts.append(llm_part)
        elif get_settings().llm.mode == "live":
            warnings.append(
                "live LLM extract returned no JSON; using heuristic parsers only"
            )
    elif get_settings().llm.mode == "live":
        warnings.append("skipped live LLM — heuristic/JSON extract already complete")

    if not parts:
        return {
            **state,
            "warnings": warnings,
            "error": {
                "code": "EXTRACT_FAILED",
                "message": "Could not extract structured case from harvested text",
                "retryable": get_settings().llm.mode == "live",
            },
        }

    merged = merge_case_dicts(*parts)
    if patient_id and not merged.get("patient_id"):
        merged["patient_id"] = patient_id
    return {**state, "case": merged, "warnings": warnings}


def node_validate_shape(state: ExtractorState) -> ExtractorState:
    if state.get("error"):
        return state
    raw = state.get("case")
    warnings = list(state.get("warnings") or [])
    if not raw:
        return {
            **state,
            "error": {
                "code": "EXTRACT_FAILED",
                "message": "Empty case after extract",
                "retryable": False,
            },
        }
    try:
        case = canonicalize_case(raw)
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "EXTRACT_FAILED",
                "message": f"canonicalize failed: {exc}",
                "retryable": False,
            },
        }
    if not case.patient_id:
        warnings.append("patient_id missing after canonicalize")
    if not case.medications:
        warnings.append("no medications extracted")
    return {
        **state,
        "case": case.model_dump(mode="json"),
        "warnings": warnings,
        "error": None,
    }


_CHECKPOINTER = MemorySaver()
_GRAPH = None


def build_extractor_graph():
    global _GRAPH
    graph = StateGraph(ExtractorState)
    graph.add_node("load_prompt", node_load_prompt)
    graph.add_node("harvest_each", node_harvest_each)
    graph.add_node("llm_extract", node_llm_extract)
    graph.add_node("validate_shape", node_validate_shape)
    graph.set_entry_point("load_prompt")
    graph.add_edge("load_prompt", "harvest_each")
    graph.add_edge("harvest_each", "llm_extract")
    graph.add_edge("llm_extract", "validate_shape")
    graph.add_edge("validate_shape", END)
    _GRAPH = graph.compile(checkpointer=_CHECKPOINTER)
    return _GRAPH


def get_extractor_graph():
    global _GRAPH
    if _GRAPH is None:
        return build_extractor_graph()
    return _GRAPH


def run_extractor(
    *,
    patient_id: str,
    files: list[dict[str, Any]],
    trace_id: str,
) -> dict[str, Any]:
    """Run LangGraph extractor with MemorySaver thread_id=trace_id."""
    if not trace_id or not str(trace_id).strip():
        return {
            "error": {
                "code": "EXTRACT_FAILED",
                "message": "trace_id is required for MemorySaver checkpointing",
            },
            "case": None,
            "warnings": [],
        }
    graph = get_extractor_graph()
    initial: ExtractorState = {
        "trace_id": trace_id,
        "patient_id": patient_id,
        "files": files,
        "harvested": {},
        "prompt": "",
        "case": None,
        "warnings": [],
        "error": None,
    }
    final = graph.invoke(
        initial,
        config={"configurable": {"thread_id": trace_id}},
    )
    if final.get("error"):
        return {
            "error": final["error"],
            "case": final.get("case"),
            "warnings": final.get("warnings") or [],
            "trace_id": trace_id,
            "harvested_keys": list((final.get("harvested") or {}).keys()),
        }
    return {
        "case": final.get("case"),
        "warnings": final.get("warnings") or [],
        "trace_id": trace_id,
        "harvested_keys": list((final.get("harvested") or {}).keys()),
        "prompt_loaded": bool(final.get("prompt")),
    }
