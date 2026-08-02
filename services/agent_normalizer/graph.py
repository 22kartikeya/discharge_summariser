"""LangGraph Clinical Normalizer — translate + abbreviate via MCP Sampling."""

from __future__ import annotations

import asyncio
import json
from typing import Any, TypedDict

from fastmcp import Client
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from discharge_ai.domain.canonicalize import canonicalize_case
from discharge_ai.infra.config import get_settings
from discharge_ai.infra.sampling import bedrock_sampling_handler
from services.mcp_clinical.server import get_mcp

# Fields that often need translation / abbreviation expansion
_TEXT_FIELDS = (
    "patient_name",
    "discharge_instructions",
    "follow_up_appointment",
    "service_line",
    "attending_physician",
)


class NormalizerState(TypedDict, total=False):
    trace_id: str
    patient_id: str
    case_in: dict[str, Any]
    source_language: str
    case_out: dict[str, Any] | None
    translation_confidence: float | None
    abbreviations_expanded: int
    sampling_model: str | None
    sampling_used: bool
    abbrev_prompt: str
    warnings: list[str]
    error: dict[str, Any] | None


def _detect_language(case: dict[str, Any]) -> str:
    for key in ("source_language", "language", "language_of_record"):
        val = case.get(key)
        if val and str(val).strip():
            token = str(val).strip().lower()
            if token in {"en", "eng", "english"}:
                return "en"
            if token.startswith("hi") or "hindi" in token or token == "hi":
                return "hi"
            if token.startswith("nl") or "dutch" in token or "nederlands" in token:
                return "nl"
            if token.startswith("es") or "spanish" in token:
                return "es"
            return token[:8]
    # Script heuristics
    blob = json.dumps(case, ensure_ascii=False)
    if any("\u0900" <= ch <= "\u097F" for ch in blob):
        return "hi"
    if any(
        w in blob.lower()
        for w in ("patiënt", "ontslag", "geneesmiddel", "allergieën", "penicilline")
    ):
        return "nl"
    return "en"


def _case_text_blob(case: dict[str, Any]) -> str:
    chunks: list[str] = []
    for key in _TEXT_FIELDS:
        val = case.get(key)
        if val:
            chunks.append(f"{key}: {val}")
    dx = case.get("discharge_diagnosis")
    if isinstance(dx, list):
        chunks.append("discharge_diagnosis: " + " | ".join(str(x) for x in dx))
    elif dx:
        chunks.append(f"discharge_diagnosis: {dx}")
    allergies = case.get("allergies")
    if isinstance(allergies, list):
        chunks.append("allergies: " + ", ".join(str(a) for a in allergies))
    meds = case.get("medications") or []
    for med in meds:
        if not isinstance(med, dict):
            continue
        name = med.get("medicine_name") or med.get("name")
        freq = med.get("frequency")
        remarks = med.get("remarks")
        chunks.append(
            f"med: {name} {med.get('strength') or ''} {freq or ''} {remarks or ''}".strip()
        )
    return "\n".join(chunks)


async def _mcp_get_abbrev_prompt(source_language: str) -> str:
    mcp = get_mcp()
    async with Client(mcp) as client:
        result = await client.get_prompt(
            "abbreviation-normalization-prompt",
            {"source_language": source_language},
        )
        msg = result.messages[0].content
        return getattr(msg, "text", None) or str(msg)


async def _mcp_lang_bridge(
    *,
    text: str,
    task: str,
    source_language: str,
) -> dict[str, Any]:
    """Call medical_lang_bridge with live Bedrock sampling_callback (FA5 Sampling)."""
    mcp = get_mcp()
    async with Client(mcp, sampling_handler=bedrock_sampling_handler) as client:
        result = await client.call_tool(
            "medical_lang_bridge",
            {
                "text": text,
                "task": task,
                "source_language": source_language,
            },
        )
        if result.is_error:
            return {
                "error": {
                    "code": "SAMPLING_FAILED",
                    "message": str(result),
                }
            }
        data = result.data if isinstance(result.data, dict) else {}
        return data


def node_detect_lang(state: NormalizerState) -> NormalizerState:
    case = dict(state.get("case_in") or {})
    lang = _detect_language(case)
    warnings = list(state.get("warnings") or [])
    warnings.append(f"detected_language={lang}")
    return {
        **state,
        "source_language": lang,
        "patient_id": str(case.get("patient_id") or state.get("patient_id") or ""),
        "warnings": warnings,
        "sampling_used": False,
        "abbreviations_expanded": 0,
    }


def node_sample_translate(state: NormalizerState) -> NormalizerState:
    if state.get("error"):
        return state
    lang = state.get("source_language") or "en"
    case = dict(state.get("case_in") or {})
    warnings = list(state.get("warnings") or [])

    if lang in {"en", "eng", "english"}:
        return {
            **state,
            "case_out": case,
            "translation_confidence": 1.0,
            "sampling_model": None,
            "warnings": warnings + ["translate_skipped_english"],
        }

    blob = _case_text_blob(case)
    if not blob.strip():
        return {
            **state,
            "case_out": case,
            "translation_confidence": 0.5,
            "warnings": warnings + ["translate_skipped_empty"],
        }

    try:
        result = asyncio.run(
            _mcp_lang_bridge(text=blob, task="translate", source_language=lang)
        )
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        code = "LLM_TIMEOUT" if "timeout" in msg.lower() else "SAMPLING_FAILED"
        return {
            **state,
            "error": {"code": code, "message": msg, "retryable": code == "LLM_TIMEOUT"},
            "warnings": warnings,
        }

    if result.get("error"):
        err = result["error"]
        return {
            **state,
            "error": {
                "code": str(err.get("code") or "SAMPLING_FAILED"),
                "message": str(err.get("message") or err),
                "retryable": True,
            },
            "sampling_used": True,
            "warnings": warnings,
        }

    # Store translated narrative blob for downstream; keep structured ids/meds
    translated = result.get("text") or ""
    confidence = float(result.get("confidence") or 0.85)
    updated = dict(case)
    updated["normalized_narrative"] = translated
    # Best-effort: if LLM returned JSON, merge
    try:
        maybe = json.loads(translated)
        if isinstance(maybe, dict):
            updated.update({k: v for k, v in maybe.items() if v not in (None, "", [])})
    except json.JSONDecodeError:
        # Map free text into instructions if empty
        if translated and not updated.get("discharge_instructions"):
            updated["discharge_instructions"] = translated
        elif translated:
            updated["discharge_instructions"] = (
                str(updated.get("discharge_instructions") or "") + "\n" + translated
            ).strip()

    updated["source_language"] = lang
    updated["translation_confidence"] = confidence
    return {
        **state,
        "case_out": updated,
        "translation_confidence": confidence,
        "sampling_model": result.get("model_used") or result.get("hint"),
        "sampling_used": True,
        "warnings": warnings,
    }


def node_expand_abbreviations(state: NormalizerState) -> NormalizerState:
    if state.get("error"):
        return state
    case = dict(state.get("case_out") or state.get("case_in") or {})
    warnings = list(state.get("warnings") or [])
    lang = state.get("source_language") or "en"
    expanded = 0

    # Always load abbreviation prompt via MCP (acceptance criterion)
    try:
        abbrev_prompt = asyncio.run(_mcp_get_abbrev_prompt(lang))
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "PROMPT_LOAD_FAILED",
                "message": f"abbreviation-normalization-prompt: {exc}",
                "retryable": False,
            },
        }

    # Collect frequency tokens that look like abbreviations
    tokens: list[str] = []
    for med in case.get("medications") or []:
        if isinstance(med, dict) and med.get("frequency"):
            tokens.append(str(med["frequency"]))
    sample = " ".join(tokens)
    if not sample.strip():
        sample = "BID QD TID QHS PRN PO"

    text = f"{abbrev_prompt}\n\nExpand these clinical abbreviations in context:\n{sample}\n"
    # Include med lines
    for med in case.get("medications") or []:
        if isinstance(med, dict):
            text += (
                f"- {med.get('medicine_name') or med.get('name')} "
                f"{med.get('frequency')} {med.get('route')}\n"
            )

    try:
        result = asyncio.run(
            _mcp_lang_bridge(
                text=text[:6000],
                task="abbreviate",
                source_language="en" if lang == "en" else lang,
            )
        )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"abbreviate_failed: {exc}")
        return {
            **state,
            "case_out": case,
            "abbrev_prompt": abbrev_prompt,
            "warnings": warnings,
            "sampling_used": True,
        }

    if result.get("error"):
        warnings.append(f"abbreviate: {result['error']}")
    else:
        case["abbreviation_notes"] = result.get("text")
        # Count known abbreviations present before expansion
        for token in ("BID", "QD", "TID", "QHS", "PRN", "PO"):
            if token in sample.upper():
                expanded += 1
        conf = result.get("confidence")
        if conf is not None and state.get("translation_confidence") is not None:
            # Blend slightly
            case["translation_confidence"] = min(
                float(state["translation_confidence"]), float(conf)
            ) if lang != "en" else float(conf)
        elif conf is not None and lang == "en":
            case["translation_confidence"] = float(conf)
        return {
            **state,
            "case_out": case,
            "abbrev_prompt": abbrev_prompt,
            "abbreviations_expanded": expanded,
            "sampling_used": True,
            "sampling_model": result.get("model_used")
            or result.get("hint")
            or state.get("sampling_model"),
            "translation_confidence": case.get("translation_confidence")
            or state.get("translation_confidence"),
            "warnings": warnings,
        }

    return {
        **state,
        "case_out": case,
        "abbrev_prompt": abbrev_prompt,
        "abbreviations_expanded": expanded,
        "sampling_used": True,
        "warnings": warnings,
    }


def node_canonicalize_fields(state: NormalizerState) -> NormalizerState:
    if state.get("error"):
        return state
    raw = dict(state.get("case_out") or state.get("case_in") or {})
    warnings = list(state.get("warnings") or [])
    # Drop helper-only keys that aren't on ClinicalCase
    for key in ("normalized_narrative", "abbreviation_notes"):
        raw.pop(key, None)
    try:
        case = canonicalize_case(raw)
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "NORMALIZE_FAILED",
                "message": str(exc),
                "retryable": False,
            },
        }
    data = case.model_dump(mode="json")
    conf = state.get("translation_confidence")
    if conf is not None:
        data["translation_confidence"] = float(conf)
        case_obj = case.model_copy(update={"translation_confidence": float(conf)})
        data = case_obj.model_dump(mode="json")
    if state.get("source_language"):
        data["source_language"] = state["source_language"]
    return {
        **state,
        "case_out": data,
        "warnings": warnings,
        "error": None,
    }


_CHECKPOINTER = MemorySaver()
_GRAPH = None


def build_normalizer_graph():
    global _GRAPH
    graph = StateGraph(NormalizerState)
    graph.add_node("detect_lang", node_detect_lang)
    graph.add_node("sample_translate", node_sample_translate)
    graph.add_node("expand_abbreviations", node_expand_abbreviations)
    graph.add_node("canonicalize_fields", node_canonicalize_fields)
    graph.set_entry_point("detect_lang")
    graph.add_edge("detect_lang", "sample_translate")
    graph.add_edge("sample_translate", "expand_abbreviations")
    graph.add_edge("expand_abbreviations", "canonicalize_fields")
    graph.add_edge("canonicalize_fields", END)
    _GRAPH = graph.compile(checkpointer=_CHECKPOINTER)
    return _GRAPH


def get_normalizer_graph():
    global _GRAPH
    if _GRAPH is None:
        return build_normalizer_graph()
    return _GRAPH


def run_normalizer(
    *,
    case: dict[str, Any],
    trace_id: str,
) -> dict[str, Any]:
    if not trace_id or not str(trace_id).strip():
        return {
            "error": {
                "code": "NORMALIZE_FAILED",
                "message": "trace_id is required for MemorySaver",
            }
        }
    graph = get_normalizer_graph()
    initial: NormalizerState = {
        "trace_id": trace_id,
        "patient_id": str(case.get("patient_id") or ""),
        "case_in": case,
        "case_out": None,
        "warnings": [],
        "sampling_used": False,
        "abbreviations_expanded": 0,
    }
    final = graph.invoke(
        initial,
        config={"configurable": {"thread_id": trace_id}},
    )
    if final.get("error"):
        return {
            "error": final["error"],
            "case": final.get("case_out"),
            "translation_confidence": final.get("translation_confidence"),
            "source_language": final.get("source_language"),
            "abbreviations_expanded": final.get("abbreviations_expanded", 0),
            "sampling_used": bool(final.get("sampling_used")),
            "warnings": final.get("warnings") or [],
            "trace_id": trace_id,
        }
    return {
        "case": final.get("case_out"),
        "translation_confidence": final.get("translation_confidence"),
        "source_language": final.get("source_language"),
        "abbreviations_expanded": final.get("abbreviations_expanded", 0),
        "sampling_used": bool(final.get("sampling_used")),
        "sampling_model": final.get("sampling_model"),
        "abbrev_prompt_loaded": bool(final.get("abbrev_prompt")),
        "warnings": final.get("warnings") or [],
        "trace_id": trace_id,
    }
