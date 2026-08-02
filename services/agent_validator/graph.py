"""LangGraph Clinical Validator — Rules → Elicit → EHR → Risk → Reporter → Push."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from fastmcp import Client
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from discharge_ai.a2a_common.push import PushClient, build_push_event
from discharge_ai.domain.enums import FindingAction, RecommendationUI, RiskLevel, Severity
from discharge_ai.domain.models import RiskAssessment, ValidationResult
from discharge_ai.domain.risk import needs_hitl_from_risk, score_findings
from discharge_ai.infra.config import get_settings
from services.mcp_clinical.server import get_mcp as get_clinical_mcp

ElicitationHandler = Callable[..., Any]


@dataclass
class _RunDeps:
    elicitation_handler: ElicitationHandler | None = None
    push_client: PushClient | None = None
    skip_push: bool = False
    warnings: list[str] = field(default_factory=list)


_RUN_DEPS: dict[str, _RunDeps] = {}


class ValidatorState(TypedDict, total=False):
    trace_id: str
    patient_id: str
    case: dict[str, Any]
    allow_elicit: bool
    rules_loaded: bool
    rules_version: str | None
    completeness: dict[str, Any] | None
    elicit_result: dict[str, Any] | None
    ehr: dict[str, Any] | None
    findings: list[dict[str, Any]]
    risk: dict[str, Any] | None
    report_uris: dict[str, str]
    result: dict[str, Any] | None
    push_status: str | None
    push_sent: bool
    warnings: list[str]
    error: dict[str, Any] | None


def _tool_data(result: Any) -> dict[str, Any]:
    if getattr(result, "is_error", False):
        return {"error": {"code": "MCP_TOOL_ERROR", "message": str(result)}}
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        return data
    return {"error": {"code": "MCP_TOOL_ERROR", "message": f"unexpected tool payload: {data!r}"}}


async def _read_rules_resources() -> dict[str, Any]:
    mcp = get_clinical_mcp()
    async with Client(mcp) as client:
        completeness = await client.read_resource("resource://clinical-rules/completeness")
        cross = await client.read_resource("resource://clinical-rules/cross-validation")
        # FastMCP may return list of contents or a wrapper
        def _text(payload: Any) -> str:
            if isinstance(payload, list) and payload:
                item = payload[0]
                return getattr(item, "text", None) or str(item)
            return getattr(payload, "text", None) or str(payload)

        return {
            "completeness_len": len(_text(completeness)),
            "cross_validation_len": len(_text(cross)),
        }


async def _call_rules(
    case: dict[str, Any],
    *,
    allow_elicit: bool,
    elicitation_handler: ElicitationHandler | None,
) -> dict[str, Any]:
    mcp = get_clinical_mcp()
    kwargs: dict[str, Any] = {}
    if allow_elicit and elicitation_handler is not None:
        kwargs["elicitation_handler"] = elicitation_handler
    async with Client(mcp, **kwargs) as client:
        result = await client.call_tool(
            "clinical_rules_engine",
            {
                "case": case,
                "mode": "completeness",
                "allow_elicit": bool(allow_elicit and elicitation_handler is not None),
            },
        )
        return _tool_data(result)


async def _call_ehr(case: dict[str, Any]) -> dict[str, Any]:
    mcp = get_clinical_mcp()
    async with Client(mcp) as client:
        result = await client.call_tool("ehr_validation_tool", {"case": case})
        return _tool_data(result)


def _call_risk(
    findings: list[dict[str, Any]],
    *,
    translation_confidence: float | None,
    service_line: str | None,
) -> dict[str, Any]:
    """Local risk scoring (secondary MCP analytics disabled)."""
    return score_findings(
        findings,
        translation_confidence=translation_confidence,
        service_line=service_line,
    )


async def _call_reporter(
    *,
    case: dict[str, Any],
    trace_id: str,
    validation_partial: dict[str, Any],
    risk: dict[str, Any],
) -> dict[str, Any]:
    mcp = get_clinical_mcp()
    async with Client(mcp) as client:
        result = await client.call_tool(
            "clinical_insight_reporter",
            {
                "case": case,
                "trace_id": trace_id,
                "validation_partial": validation_partial,
                "risk": risk,
            },
        )
        return _tool_data(result)


def node_load_rules_resources(state: ValidatorState) -> ValidatorState:
    if state.get("error"):
        return state
    warnings = list(state.get("warnings") or [])
    try:
        meta = asyncio.run(_read_rules_resources())
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "RULES_LOAD_FAILED",
                "message": str(exc),
                "retryable": True,
            },
        }
    warnings.append(
        f"rules_resources_loaded completeness={meta['completeness_len']} "
        f"cross={meta['cross_validation_len']}"
    )
    return {
        **state,
        "rules_loaded": True,
        "warnings": warnings,
    }


def node_completeness(state: ValidatorState) -> ValidatorState:
    if state.get("error"):
        return state
    case = dict(state.get("case") or {})
    try:
        data = asyncio.run(_call_rules(case, allow_elicit=False, elicitation_handler=None))
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "RULES_LOAD_FAILED",
                "message": str(exc),
                "retryable": True,
            },
        }
    if data.get("error") and data["error"].get("code") not in {None, ""}:
        # Completeness without elicit should not return ELICIT_*
        return {
            **state,
            "error": {
                "code": str(data["error"].get("code") or "RULES_LOAD_FAILED"),
                "message": str(data["error"].get("message") or data["error"]),
                "retryable": False,
            },
            "completeness": data,
        }
    merged_case = data.get("case") if isinstance(data.get("case"), dict) else case
    return {
        **state,
        "case": merged_case,
        "completeness": data,
        "rules_version": data.get("rules_version") or state.get("rules_version"),
        "findings": list(data.get("findings") or []),
    }


def node_elicit_if_needed(state: ValidatorState) -> ValidatorState:
    if state.get("error"):
        return state
    completeness = dict(state.get("completeness") or {})
    soft = list(completeness.get("missing_soft") or [])
    blocking = list(completeness.get("missing_blocking") or [])
    allow = bool(state.get("allow_elicit"))
    warnings = list(state.get("warnings") or [])
    deps = _RUN_DEPS.get(state.get("trace_id") or "", _RunDeps())

    if blocking or not soft or not allow:
        if soft and not allow:
            warnings.append("elicit_skipped_allow_false")
        elif soft and allow and deps.elicitation_handler is None:
            warnings.append("elicit_skipped_no_handler")
        return {
            **state,
            "elicit_result": None,
            "warnings": warnings,
        }

    if deps.elicitation_handler is None:
        warnings.append("elicit_pending_no_handler")
        return {
            **state,
            "elicit_result": {"action": "pending", "reason": "no_handler"},
            "warnings": warnings,
        }

    case = dict(state.get("case") or {})
    try:
        data = asyncio.run(
            _call_rules(
                case,
                allow_elicit=True,
                elicitation_handler=deps.elicitation_handler,
            )
        )
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "ELICIT_CANCELLED",
                "message": str(exc),
                "retryable": False,
            },
        }

    err = data.get("error")
    if isinstance(err, dict) and err.get("code") == "ELICIT_CANCELLED":
        return {
            **state,
            "error": {
                "code": "ELICIT_CANCELLED",
                "message": str(err.get("message") or "elicitation cancelled"),
                "retryable": False,
            },
            "elicit_result": data.get("elicit_result") or {"action": "cancel"},
            "completeness": data,
        }

    merged_case = data.get("case") if isinstance(data.get("case"), dict) else case
    findings = list(data.get("findings") or [])
    return {
        **state,
        "case": merged_case,
        "completeness": data,
        "elicit_result": data.get("elicit_result"),
        "rules_version": data.get("rules_version") or state.get("rules_version"),
        "findings": findings,
        "warnings": warnings,
    }


def node_ehr_cross_val(state: ValidatorState) -> ValidatorState:
    if state.get("error"):
        return state
    case = dict(state.get("case") or {})
    try:
        data = asyncio.run(_call_ehr(case))
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "EHR_UNAVAILABLE",
                "message": str(exc),
                "retryable": True,
            },
        }
    if isinstance(data.get("error"), dict):
        code = str(data["error"].get("code") or "EHR_UNAVAILABLE")
        return {
            **state,
            "error": {
                "code": code,
                "message": str(data["error"].get("message") or data["error"]),
                "retryable": code == "EHR_UNAVAILABLE",
            },
            "ehr": data,
        }

    findings = list(state.get("findings") or [])
    findings.extend(list(data.get("findings") or []))
    return {
        **state,
        "ehr": data,
        "findings": findings,
    }


def node_risk_score(state: ValidatorState) -> ValidatorState:
    if state.get("error"):
        return state
    case = dict(state.get("case") or {})
    findings = list(state.get("findings") or [])
    conf = case.get("translation_confidence")
    try:
        conf_f = float(conf) if conf is not None else None
    except (TypeError, ValueError):
        conf_f = None
    service_line = case.get("service_line")
    try:
        data = _call_risk(
            findings,
            translation_confidence=conf_f,
            service_line=str(service_line) if service_line else None,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "RISK_SCORE_FAILED",
                "message": str(exc),
                "retryable": True,
            },
        }
    if isinstance(data.get("error"), dict):
        return {
            **state,
            "error": {
                "code": str(data["error"].get("code") or "RISK_SCORE_FAILED"),
                "message": str(data["error"].get("message") or data["error"]),
                "retryable": True,
            },
        }
    return {**state, "risk": data}


def node_reporter(state: ValidatorState) -> ValidatorState:
    if state.get("error"):
        return state
    case = dict(state.get("case") or {})
    completeness = dict(state.get("completeness") or {})
    ehr = dict(state.get("ehr") or {})
    risk = dict(state.get("risk") or {})
    findings = list(state.get("findings") or [])
    validation_partial = {
        "findings": findings,
        "discharge_blocked": bool(completeness.get("discharge_blocked")),
        "missing_blocking": list(completeness.get("missing_blocking") or []),
        "missing_soft": list(completeness.get("missing_soft") or []),
        "ehr_critical_count": ehr.get("critical_count"),
        "has_allergy_contradiction": ehr.get("has_allergy_contradiction"),
        "elicit_result": state.get("elicit_result"),
        "rules_version": state.get("rules_version") or completeness.get("rules_version"),
    }
    try:
        data = asyncio.run(
            _call_reporter(
                case=case,
                trace_id=str(state.get("trace_id") or ""),
                validation_partial=validation_partial,
                risk=risk,
            )
        )
    except Exception as exc:  # noqa: BLE001
        return {
            **state,
            "error": {
                "code": "REPORT_WRITE_FAILED",
                "message": str(exc),
                "retryable": True,
            },
        }
    if isinstance(data.get("error"), dict):
        return {
            **state,
            "error": {
                "code": str(data["error"].get("code") or "REPORT_WRITE_FAILED"),
                "message": str(data["error"].get("message") or data["error"]),
                "retryable": True,
            },
        }
    uris: dict[str, str] = {}
    for key in ("json_uri", "html_uri", "pdf_uri"):
        if data.get(key):
            uris[key.replace("_uri", "")] = str(data[key])
    # Also accept paths dict
    paths = data.get("paths") if isinstance(data.get("paths"), dict) else {}
    for key, val in paths.items():
        uris.setdefault(str(key), str(val))
    return {
        **state,
        "report_uris": uris,
        "rules_version": data.get("rules_version") or state.get("rules_version"),
    }


def _risk_model(raw: dict[str, Any] | None) -> RiskAssessment:
    data = raw or {}
    level_raw = str(data.get("level") or RiskLevel.LOW.value)
    try:
        level = RiskLevel(level_raw)
    except ValueError:
        level = RiskLevel.LOW
    ui_raw = str(data.get("recommendation_ui") or RecommendationUI.APPROVE.value)
    try:
        ui = RecommendationUI(ui_raw)
    except ValueError:
        ui = RecommendationUI.APPROVE
    return RiskAssessment(
        score=float(data.get("score") or 0.0),
        level=level,
        hard_guardrails_triggered=list(
            data.get("hard_guardrails") or data.get("hard_guardrails_triggered") or []
        ),
        recommendation_yaml=data.get("recommendation_yaml"),
        recommendation_ui=ui,
    )


def node_assemble_result(state: ValidatorState) -> ValidatorState:
    if state.get("error"):
        return state
    case = dict(state.get("case") or {})
    completeness = dict(state.get("completeness") or {})
    ehr = dict(state.get("ehr") or {})
    findings = list(state.get("findings") or [])
    risk = _risk_model(state.get("risk"))
    missing_blocking = list(completeness.get("missing_blocking") or [])
    missing_soft = list(completeness.get("missing_soft") or [])

    block_actions = any(
        str(f.get("action")) == FindingAction.BLOCK.value
        or str(f.get("action")) == "Block"
        for f in findings
    )
    critical = any(
        str(f.get("severity")) == Severity.CRITICAL.value for f in findings
    )
    discharge_blocked = bool(
        completeness.get("discharge_blocked")
        or missing_blocking
        or ehr.get("has_allergy_contradiction")
        or block_actions
        or risk.level == RiskLevel.HIGH
        or bool(risk.hard_guardrails_triggered)
    )
    elicit = state.get("elicit_result") or {}
    elicitation_pending = (
        bool(completeness.get("elicitation_pending"))
        or elicit.get("action") == "pending"
        or (bool(missing_soft) and elicit.get("action") not in {"accept"})
    )
    # Soft Low-risk gaps (e.g. missing address weight 1 → P1020) stay
    # auto-releasable: HITL-1 form may still show, but needs_hitl / HITL-2 gate
    # follow risk + hard blocks, not soft gaps alone.
    soft_low_auto = (
        elicitation_pending
        and risk.level == RiskLevel.LOW
        and not discharge_blocked
        and not critical
        and elicit.get("action") != "decline"
    )
    needs_hitl = bool(
        needs_hitl_from_risk(risk)
        or critical
        or discharge_blocked
        or elicit.get("action") == "decline"
        or (elicitation_pending and not soft_low_auto)
    )

    # Completeness score: fraction of (blocking+soft) filled — soft heuristic
    soft_n = len(missing_soft)
    block_n = len(missing_blocking)
    gaps = soft_n + block_n
    completeness_score = 1.0 if gaps == 0 else max(0.0, 1.0 - (gaps / max(gaps + 4, 1)))

    result = ValidationResult(
        patient_id=str(case.get("patient_id") or state.get("patient_id") or ""),
        trace_id=str(state.get("trace_id") or ""),
        findings=findings,  # type: ignore[arg-type]
        risk=risk,
        discharge_blocked=discharge_blocked,
        needs_hitl=needs_hitl,
        elicitation_pending=bool(elicitation_pending and not discharge_blocked),
        completeness_score=completeness_score,
        rules_version=state.get("rules_version") or completeness.get("rules_version"),
        report_uris=dict(state.get("report_uris") or {}),
        missing_blocking=missing_blocking,
        missing_soft=missing_soft,
    )

    if discharge_blocked:
        push_status = "blocked"
    elif needs_hitl:
        push_status = "needs_hitl"
    else:
        push_status = "ok"

    # Push validation_complete
    deps = _RUN_DEPS.get(state.get("trace_id") or "", _RunDeps())
    push_sent = False
    warnings = list(state.get("warnings") or [])
    if not deps.skip_push:
        artifact = (
            result.report_uris.get("json")
            or result.report_uris.get("html")
            or next(iter(result.report_uris.values()), None)
        )
        event = build_push_event(
            trace_id=result.trace_id,
            patient_id=result.patient_id,
            event_type="validation_complete",
            status=push_status,
            artifact_uri=artifact,
        )
        try:
            client = deps.push_client
            if client is None:
                client = PushClient(get_settings().urls.push_webhook_url)
            client.send(event)
            push_sent = True
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"push_failed: {exc}")

    return {
        **state,
        "result": result.model_dump(mode="json"),
        "push_status": push_status,
        "push_sent": push_sent,
        "warnings": warnings,
        "error": None,
    }


_CHECKPOINTER = MemorySaver()
_GRAPH = None


def build_validator_graph():
    global _GRAPH
    graph = StateGraph(ValidatorState)
    graph.add_node("load_rules_resources", node_load_rules_resources)
    graph.add_node("completeness", node_completeness)
    graph.add_node("elicit_if_needed", node_elicit_if_needed)
    graph.add_node("ehr_cross_val", node_ehr_cross_val)
    graph.add_node("risk_score", node_risk_score)
    graph.add_node("reporter", node_reporter)
    graph.add_node("assemble_result", node_assemble_result)
    graph.set_entry_point("load_rules_resources")
    graph.add_edge("load_rules_resources", "completeness")
    graph.add_edge("completeness", "elicit_if_needed")
    graph.add_edge("elicit_if_needed", "ehr_cross_val")
    graph.add_edge("ehr_cross_val", "risk_score")
    graph.add_edge("risk_score", "reporter")
    graph.add_edge("reporter", "assemble_result")
    graph.add_edge("assemble_result", END)
    _GRAPH = graph.compile(checkpointer=_CHECKPOINTER)
    return _GRAPH


def get_validator_graph():
    global _GRAPH
    if _GRAPH is None:
        return build_validator_graph()
    return _GRAPH


def run_validator(
    *,
    case: dict[str, Any],
    trace_id: str,
    allow_elicit: bool = False,
    elicitation_handler: ElicitationHandler | None = None,
    push_client: PushClient | None = None,
    skip_push: bool = False,
) -> dict[str, Any]:
    if not trace_id or not str(trace_id).strip():
        return {
            "error": {
                "code": "VALIDATE_FAILED",
                "message": "trace_id is required for MemorySaver",
            }
        }

    _RUN_DEPS[trace_id] = _RunDeps(
        elicitation_handler=elicitation_handler,
        push_client=push_client,
        skip_push=skip_push,
    )
    try:
        graph = get_validator_graph()
        initial: ValidatorState = {
            "trace_id": trace_id,
            "patient_id": str(case.get("patient_id") or ""),
            "case": case,
            "allow_elicit": allow_elicit,
            "rules_loaded": False,
            "findings": [],
            "report_uris": {},
            "warnings": [],
            "push_sent": False,
        }
        final = graph.invoke(
            initial,
            config={"configurable": {"thread_id": trace_id}},
        )
    finally:
        _RUN_DEPS.pop(trace_id, None)

    if final.get("error"):
        return {
            "error": final["error"],
            "result": final.get("result"),
            "case": final.get("case"),
            "warnings": final.get("warnings") or [],
            "trace_id": trace_id,
            "rules_loaded": bool(final.get("rules_loaded")),
            "push_sent": bool(final.get("push_sent")),
        }
    return {
        "result": final.get("result"),
        "case": final.get("case"),
        "push_status": final.get("push_status"),
        "push_sent": bool(final.get("push_sent")),
        "rules_loaded": bool(final.get("rules_loaded")),
        "reporter_invoked": bool(final.get("report_uris")),
        "warnings": final.get("warnings") or [],
        "trace_id": trace_id,
    }
