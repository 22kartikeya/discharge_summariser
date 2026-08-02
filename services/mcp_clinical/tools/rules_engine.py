"""Clinical Rules Engine — completeness mode + soft-gap MCP Elicitation (HITL-1).

Contract:
  Input:  { case, mode: "completeness", allow_elicit?: bool }
  Output: { missing_blocking, missing_soft, findings, elicit_*, case, status, ... }

FA5 rule: elicit only for soft gaps — never for Table 3 blocking fields.
"""

from __future__ import annotations

import hashlib
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field, create_model

from discharge_ai.domain.canonicalize import canonicalize_case
from discharge_ai.domain.completeness import (
    discharge_blocked_by_completeness,
    missing_blocking_fields,
    missing_prescription_blocking,
    missing_soft_fields,
)
from discharge_ai.domain.enums import FindingAction, Severity
from discharge_ai.domain.models import ClinicalCase, Finding
from discharge_ai.infra.config import get_settings

ElicitFn = Callable[..., Awaitable[Any]]


def rules_version_sha256() -> str:
    path = get_settings().abs_path(get_settings().paths.rules_yaml)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def _finding(
    *,
    rule_id: str,
    severity: Severity,
    action: FindingAction,
    message: str,
    field: str | None = None,
) -> dict[str, Any]:
    return Finding(
        rule_id=rule_id,
        severity=severity,
        action=action,
        message=message,
        field=field,
        weight_key="missing_mandatory_field" if action == FindingAction.BLOCK else None,
    ).model_dump(mode="json")


def build_completeness_findings(
    case: ClinicalCase,
) -> tuple[list[str], list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    blocking = missing_blocking_fields(case)
    soft = missing_soft_fields(case)
    rx_gaps = missing_prescription_blocking(case.medications)

    findings: list[dict[str, Any]] = []
    for field in blocking:
        findings.append(
            _finding(
                rule_id="completeness_blocking",
                severity=Severity.CRITICAL,
                action=FindingAction.BLOCK,
                field=field,
                message=f"Missing blocking discharge field: {field}",
            )
        )
    for gap in rx_gaps:
        med = gap.get("medicine_name") or f"index={gap.get('index')}"
        for field in gap.get("missing") or []:
            findings.append(
                _finding(
                    rule_id="completeness_blocking",
                    severity=Severity.CRITICAL,
                    action=FindingAction.BLOCK,
                    field=f"medications[{gap.get('index')}].{field}",
                    message=f"Incomplete prescription for {med}: missing {field}",
                )
            )
    for field in soft:
        findings.append(
            _finding(
                rule_id="completeness_soft",
                severity=Severity.WARNING,
                action=FindingAction.FLAG,
                field=field,
                message=f"Soft completeness gap (elicitable): {field}",
            )
        )
    return blocking, soft, rx_gaps, findings


def soft_elicit_model(missing_soft: list[str]) -> type[BaseModel]:
    """Dynamic Pydantic model for MCP elicit — only soft gap fields.

    MCP elicitation schemas allow only primitive types (no null unions),
    so fields are required strings (empty string = skip/leave unset).
    """
    if not missing_soft:
        return create_model("SoftElicitEmpty")  # type: ignore[call-overload]
    fields: dict[str, Any] = {
        name: (
            str,
            Field(default="", description=f"Provide value for {name} (empty to skip)"),
        )
        for name in missing_soft
    }
    return create_model("SoftElicitPayload", **fields)  # type: ignore[call-overload]


def soft_elicit_schema(missing_soft: list[str]) -> dict[str, Any]:
    model = soft_elicit_model(missing_soft)
    return model.model_json_schema()


def merge_soft_answers(case: ClinicalCase, answers: dict[str, Any]) -> ClinicalCase:
    data = case.model_dump()
    for key, value in (answers or {}).items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        data[key] = value
    return ClinicalCase.model_validate(data)


def _status(
    blocking: list[str],
    soft: list[str],
    rx_gaps: list[dict[str, Any]],
) -> str:
    if blocking or rx_gaps:
        return "incomplete_blocking"
    if soft:
        return "incomplete_soft"
    return "complete"


def _elicit_action(result: Any) -> str:
    action = getattr(result, "action", None)
    if action:
        return str(action)
    name = type(result).__name__.lower()
    if "accept" in name:
        return "accept"
    if "decline" in name:
        return "decline"
    if "cancel" in name:
        return "cancel"
    return "unknown"


def _elicit_data(result: Any) -> dict[str, Any]:
    data = getattr(result, "data", None)
    if data is None:
        return {}
    if isinstance(data, BaseModel):
        return data.model_dump()
    if isinstance(data, dict):
        return data
    # Scalar wrap
    return {"value": data}


async def run_rules_engine(
    *,
    case: dict[str, Any] | ClinicalCase,
    mode: str = "completeness",
    allow_elicit: bool = True,
    elicit_fn: ElicitFn | None = None,
) -> dict[str, Any]:
    """Core Rules Engine (completeness). Optional elicit via injectable callback."""
    mode_norm = (mode or "completeness").strip().lower()
    if mode_norm != "completeness":
        return {
            "error": {
                "code": "UNSUPPORTED_FORMAT",
                "message": f"Only mode='completeness' is supported in Phase 12; got '{mode}'",
            }
        }

    clinical = (
        case
        if isinstance(case, ClinicalCase)
        else canonicalize_case(case if isinstance(case, dict) else dict(case))
    )

    blocking, soft, rx_gaps, findings = build_completeness_findings(clinical)
    status = _status(blocking, soft, rx_gaps)
    version = rules_version_sha256()

    base: dict[str, Any] = {
        "mode": mode_norm,
        "missing_blocking": blocking,
        "missing_soft": soft,
        "prescription_gaps": rx_gaps,
        "findings": findings,
        "discharge_blocked": discharge_blocked_by_completeness(clinical),
        "status": status,
        "complete": status == "complete",
        "elicit_schema": None,
        "elicit_result": None,
        "elicitation_pending": False,
        "rules_version": version,
        "case": clinical.model_dump(mode="json"),
    }

    # Never elicit on blocking gaps
    if status == "incomplete_blocking":
        base["elicit_result"] = {
            "action": None,
            "reason": "blocking_gaps_present",
            "message": "Elicitation skipped — blocking completeness gaps must be fixed upstream",
        }
        return base

    if status != "incomplete_soft" or not soft:
        return base

    schema = soft_elicit_schema(soft)
    base["elicit_schema"] = schema

    if not allow_elicit:
        base["elicitation_pending"] = True
        base["elicit_result"] = {
            "action": None,
            "reason": "allow_elicit_false",
            "message": "Soft gaps present; elicitation not requested",
        }
        return base

    if elicit_fn is None:
        base["elicitation_pending"] = True
        base["elicit_result"] = {
            "action": None,
            "reason": "no_elicit_callback",
            "message": "Soft gaps present; no elicit callback available",
        }
        return base

    message = (
        "Soft clinical fields are missing. Please provide values for: "
        + ", ".join(soft)
    )
    response_type = soft_elicit_model(soft)

    try:
        result = await elicit_fn(
            message,
            response_type,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            **base,
            "error": {"code": "ELICIT_FAILED", "message": str(exc)},
            "elicitation_pending": True,
        }

    action = _elicit_action(result)
    if action == "cancel":
        return {
            **base,
            "error": {
                "code": "ELICIT_CANCELLED",
                "message": "User cancelled soft-gap elicitation",
            },
            "elicit_result": {"action": "cancel"},
            "elicitation_pending": False,
        }

    if action == "decline":
        # Soft gaps remain as unresolved findings
        return {
            **base,
            "elicit_result": {"action": "decline"},
            "elicitation_pending": False,
            "status": "incomplete_soft",
            "complete": False,
        }

    if action == "accept":
        answers = _elicit_data(result)
        merged = merge_soft_answers(clinical, answers)
        blocking2, soft2, rx2, findings2 = build_completeness_findings(merged)
        status2 = _status(blocking2, soft2, rx2)
        return {
            "mode": mode_norm,
            "missing_blocking": blocking2,
            "missing_soft": soft2,
            "prescription_gaps": rx2,
            "findings": findings2,
            "discharge_blocked": discharge_blocked_by_completeness(merged),
            "status": status2,
            "complete": status2 == "complete",
            "elicit_schema": schema,
            "elicit_result": {"action": "accept", "content": answers},
            "elicitation_pending": False,
            "rules_version": version,
            "case": merged.model_dump(mode="json"),
        }

    return {
        **base,
        "error": {
            "code": "ELICIT_FAILED",
            "message": f"Unexpected elicit action: {action}",
        },
        "elicit_result": {"action": action},
    }
