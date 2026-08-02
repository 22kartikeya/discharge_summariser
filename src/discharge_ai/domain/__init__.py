"""Domain package — shared clinical models and helpers."""

from discharge_ai.domain.canonicalize import canonicalize_case, load_case_json
from discharge_ai.domain.completeness import (
    discharge_blocked_by_completeness,
    missing_blocking_fields,
    missing_prescription_blocking,
    missing_soft_fields,
)
from discharge_ai.domain.enums import RuleId, RiskLevel, Severity
from discharge_ai.domain.models import (
    ClinicalCase,
    Finding,
    Medication,
    RiskAssessment,
    ValidationResult,
)
from discharge_ai.domain.risk import compute_risk_level, needs_hitl_from_risk, score_findings

__all__ = [
    "ClinicalCase",
    "Finding",
    "Medication",
    "RiskAssessment",
    "ValidationResult",
    "RuleId",
    "RiskLevel",
    "Severity",
    "canonicalize_case",
    "load_case_json",
    "missing_blocking_fields",
    "missing_soft_fields",
    "missing_prescription_blocking",
    "discharge_blocked_by_completeness",
    "compute_risk_level",
    "needs_hitl_from_risk",
    "score_findings",
]
