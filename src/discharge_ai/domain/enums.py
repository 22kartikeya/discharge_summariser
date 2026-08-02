"""Domain enums — FA5 Table 4 rule IDs, severities, risk levels."""

from __future__ import annotations

from enum import Enum


class DocType(str, Enum):
    DISCHARGE = "discharge"
    LAB = "lab"
    BILL = "bill"


class Severity(str, Enum):
    INFO = "Info"
    WARNING = "Warning"
    CRITICAL = "Critical"


class FindingAction(str, Enum):
    FLAG = "Flag"
    BLOCK = "Block"


class RiskLevel(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class RecommendationUI(str, Enum):
    APPROVE = "Approve"
    EDIT = "Edit"
    REJECT = "Reject"


class RuleId(str, Enum):
    """FA5 Table 4 cross-validation rule IDs (authoritative)."""

    MED_OMISSION_CHECK = "med_omission_check"
    ALLERGY_CONTRADICTION_CHECK = "allergy_contradiction_check"
    DIAGNOSIS_MISMATCH_CHECK = "diagnosis_mismatch_check"
    FOLLOW_UP_MISSING_CHECK = "follow_up_missing_check"
    LAB_FOLLOW_UP_MISMATCH_CHECK = "lab_follow_up_mismatch_check"
    DISCHARGE_APPROVAL_CHECK = "discharge_approval_check"
    BILL_SETTLEMENT_CHECK = "bill_settlement_check"


# Table 4 severity / action defaults
RULE_META: dict[RuleId, tuple[Severity, FindingAction]] = {
    RuleId.MED_OMISSION_CHECK: (Severity.WARNING, FindingAction.FLAG),
    RuleId.ALLERGY_CONTRADICTION_CHECK: (Severity.CRITICAL, FindingAction.BLOCK),
    RuleId.DIAGNOSIS_MISMATCH_CHECK: (Severity.WARNING, FindingAction.FLAG),
    RuleId.FOLLOW_UP_MISSING_CHECK: (Severity.CRITICAL, FindingAction.BLOCK),
    RuleId.LAB_FOLLOW_UP_MISMATCH_CHECK: (Severity.WARNING, FindingAction.FLAG),
    RuleId.DISCHARGE_APPROVAL_CHECK: (Severity.CRITICAL, FindingAction.BLOCK),
    RuleId.BILL_SETTLEMENT_CHECK: (Severity.CRITICAL, FindingAction.BLOCK),
}


# Map FA5 RuleId → rules.yaml weight key
RULE_WEIGHT_KEY: dict[RuleId, str] = {
    RuleId.MED_OMISSION_CHECK: "medication_omission",
    RuleId.ALLERGY_CONTRADICTION_CHECK: "allergy_contradiction",
    RuleId.DIAGNOSIS_MISMATCH_CHECK: "diagnosis_mismatch",
    RuleId.FOLLOW_UP_MISSING_CHECK: "followup_missing",
    RuleId.LAB_FOLLOW_UP_MISMATCH_CHECK: "abnormal_lab_unresolved",
    RuleId.DISCHARGE_APPROVAL_CHECK: "missing_mandatory_field",
    RuleId.BILL_SETTLEMENT_CHECK: "bill_unpaid_with_discharge_ok",
}
