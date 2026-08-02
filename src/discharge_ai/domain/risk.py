"""Risk scoring helpers — thresholds from rules.yaml (defaults: 2 / 8)."""

from __future__ import annotations

from typing import Any

from discharge_ai.domain.enums import RULE_WEIGHT_KEY, RecommendationUI, RiskLevel, RuleId
from discharge_ai.domain.models import RiskAssessment
from discharge_ai.domain.risk_matrix import load_risk_matrix

# Defaults match rules.yaml risk_scoring_matrix.thresholds
DEFAULT_LOW_MAX = 2
DEFAULT_MEDIUM_MAX = 8

RECOMMENDATION_YAML = {
    RiskLevel.LOW: "Approve — Auto-release",
    RiskLevel.MEDIUM: "Needs Review for any data entry mistakes — Standard HITL",
    RiskLevel.HIGH: "Urgent Attention — Block release",
}

RECOMMENDATION_UI = {
    RiskLevel.LOW: RecommendationUI.APPROVE,
    RiskLevel.MEDIUM: RecommendationUI.EDIT,
    RiskLevel.HIGH: RecommendationUI.REJECT,
}


def compute_risk_level(
    score: float,
    *,
    low_max: float = DEFAULT_LOW_MAX,
    medium_max: float = DEFAULT_MEDIUM_MAX,
    hard_guardrails: list[str] | None = None,
) -> RiskAssessment:
    """Map numeric score (+ optional hard guardrails) to RiskAssessment.

    Rules:
      score <= low_max      → Low (auto-approve)
      score <= medium_max   → Medium (standard HITL)
      score >  medium_max   → High (escalate)
      any hard guardrail    → forced High
    """
    hard = list(hard_guardrails or [])
    if hard:
        level = RiskLevel.HIGH
    elif score <= low_max:
        level = RiskLevel.LOW
    elif score <= medium_max:
        level = RiskLevel.MEDIUM
    else:
        level = RiskLevel.HIGH

    return RiskAssessment(
        score=float(score),
        level=level,
        hard_guardrails_triggered=hard,
        recommendation_yaml=RECOMMENDATION_YAML[level],
        recommendation_ui=RECOMMENDATION_UI[level],
    )


def needs_hitl_from_risk(risk: RiskAssessment) -> bool:
    """HITL-2 gate: Medium/High or any hard guardrail."""
    return risk.level != RiskLevel.LOW or bool(risk.hard_guardrails_triggered)


def _guardrail_keys_for_finding(finding: dict[str, Any]) -> list[str]:
    """Map a Finding to YAML hard-guardrail key names."""
    keys: list[str] = []
    weight_key = finding.get("weight_key")
    if weight_key:
        keys.append(str(weight_key))
    rule_id = str(finding.get("rule_id") or "")
    if rule_id.endswith("_check"):
        keys.append(rule_id[: -len("_check")])
    if rule_id:
        keys.append(rule_id)
    try:
        rid = RuleId(rule_id)
        keys.append(RULE_WEIGHT_KEY[rid])
    except ValueError:
        pass
    return list(dict.fromkeys(keys))


def score_findings(
    findings: list[dict[str, Any]] | None,
    *,
    translation_confidence: float | None = None,
    service_line: str | None = None,
) -> dict[str, Any]:
    """Calculate risk score from findings using rules.yaml weights/thresholds.

    Returns dict with score, level, hard_guardrails, recommendation_*, breakdown.
    """
    matrix = load_risk_matrix()
    weights: dict[str, float] = matrix["weights"]
    hard_set = set(matrix["hard_guardrails"])
    low_max = float(matrix["low_max"])
    medium_max = float(matrix["medium_max"])
    conf_min = float(matrix["translation_confidence_min"])

    score = 0.0
    hard: list[str] = []
    breakdown: list[dict[str, Any]] = []

    for finding in findings or []:
        wkey = finding.get("weight_key")
        if not wkey:
            try:
                rid = RuleId(str(finding.get("rule_id")))
                wkey = RULE_WEIGHT_KEY[rid]
            except ValueError:
                wkey = None
        weight = finding.get("weight")
        if weight is None and wkey:
            weight = weights.get(str(wkey), 0.0)
        weight_f = float(weight or 0.0)
        score += weight_f
        breakdown.append(
            {
                "rule_id": finding.get("rule_id"),
                "weight_key": wkey,
                "weight": weight_f,
            }
        )
        for gkey in _guardrail_keys_for_finding({**finding, "weight_key": wkey}):
            if gkey in hard_set and gkey not in hard:
                hard.append(gkey)

    if translation_confidence is not None and translation_confidence < conf_min:
        score += float(weights.get("low_translation_confidence", 3))
        g = "translation_confidence_below_threshold"
        if g in hard_set and g not in hard:
            hard.append(g)
        breakdown.append(
            {
                "rule_id": "translation_confidence",
                "weight_key": "low_translation_confidence",
                "weight": float(weights.get("low_translation_confidence", 3)),
            }
        )

    if service_line:
        line = service_line.strip().lower()
        for name, guard in (
            ("pediatric", "service_line_pediatric"),
            ("obstetric", "service_line_obstetric"),
            ("oncology", "service_line_oncology"),
        ):
            if name in line and guard in hard_set and guard not in hard:
                hard.append(guard)

    assessment = compute_risk_level(
        score,
        low_max=low_max,
        medium_max=medium_max,
        hard_guardrails=hard,
    )
    return {
        "score": assessment.score,
        "level": assessment.level.value,
        "hard_guardrails": assessment.hard_guardrails_triggered,
        "recommendation_yaml": assessment.recommendation_yaml,
        "recommendation_ui": assessment.recommendation_ui.value,
        "thresholds": {"low_max": low_max, "medium_max": medium_max},
        "breakdown": breakdown,
    }
