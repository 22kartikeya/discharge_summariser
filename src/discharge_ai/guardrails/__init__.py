"""Responsible AI guardrails (PII, injection, toxicity, hallucination, HITL escalation)."""

from discharge_ai.guardrails.hallucination import HallucinationChecker, HallucinationVerdict
from discharge_ai.guardrails.hitl_escalation import HITLEscalationGuard, must_escalate_hitl
from discharge_ai.guardrails.injection import InjectionVerdict, PromptInjectionGuard, is_injection
from discharge_ai.guardrails.logging_sink import PipelineLogger
from discharge_ai.guardrails.pii import PIIRedactor, RedactionResult, redact_pii
from discharge_ai.guardrails.toxicity import ToxicityFilter, ToxicityVerdict, apply_toxicity_filter

__all__ = [
    "HallucinationChecker",
    "HallucinationVerdict",
    "HITLEscalationGuard",
    "InjectionVerdict",
    "PIIRedactor",
    "PipelineLogger",
    "PromptInjectionGuard",
    "RedactionResult",
    "ToxicityFilter",
    "ToxicityVerdict",
    "apply_toxicity_filter",
    "is_injection",
    "must_escalate_hitl",
    "redact_pii",
]
