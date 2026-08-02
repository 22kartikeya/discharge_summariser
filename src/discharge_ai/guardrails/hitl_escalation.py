"""HITL escalation policy — Table 12 hard gate helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class EscalationDecision:
    escalate: bool
    reasons: list[str]
    code: str | None = None


class HITLEscalationGuard:
    """Decide whether Summary must be withheld (HITL-2)."""

    def evaluate(self, validation: dict[str, Any] | None) -> EscalationDecision:
        if not validation:
            return EscalationDecision(
                escalate=True,
                reasons=["missing_validation"],
                code="HITL_ESCALATION",
            )
        reasons: list[str] = []
        if validation.get("discharge_blocked"):
            reasons.append("discharge_blocked")
        if validation.get("needs_hitl"):
            reasons.append("needs_hitl")
        risk = validation.get("risk") or {}
        level = str(risk.get("level") or "")
        if level in {"High", "high", "Medium", "medium"}:
            reasons.append(f"risk_level={level}")
        hard = risk.get("hard_guardrails_triggered") or risk.get("hard_guardrails") or []
        if hard:
            reasons.append("hard_guardrails")
        findings = validation.get("findings") or []
        if any(str(f.get("severity")) == "Critical" for f in findings):
            reasons.append("critical_finding")
        escalate = bool(reasons)
        return EscalationDecision(
            escalate=escalate,
            reasons=reasons,
            code="HITL_ESCALATION" if escalate else None,
        )


def must_escalate_hitl(validation: dict[str, Any] | None) -> bool:
    return HITLEscalationGuard().evaluate(validation).escalate
