"""Core domain Pydantic models for the discharge pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from discharge_ai.domain.enums import (
    DocType,
    FindingAction,
    RecommendationUI,
    RiskLevel,
    RuleId,
    Severity,
)


class DocumentRef(BaseModel):
    path: str
    doc_type: DocType
    mime: str | None = None
    language_hint: str | None = None
    ocr_used: bool = False


class Medication(BaseModel):
    sl_no: int | None = None
    medicine_name: str | None = None
    strength: str | None = None
    dosage: str | None = None
    frequency: str | None = None
    route: str | None = None
    period: str | None = None
    remarks: str | None = None
    total_quantity: str | int | None = None


class LabResult(BaseModel):
    test: str | None = None
    value: str | float | int | None = None
    unit: str | None = None
    flag: str | None = None
    ref_range: str | None = None
    abnormal: bool | None = None
    action: str | None = None


class BillSummary(BaseModel):
    bill_id: str | None = None
    hospital_name: str | None = None
    billing_date: str | None = None
    total_amount: float | int | str | None = None
    currency: str | None = "INR"
    payment_status: str | None = None
    line_items: list[dict[str, Any]] = Field(default_factory=list)


class ClinicalCase(BaseModel):
    """Canonical clinical case — storage keys match rules.yaml."""

    patient_id: str | None = None
    patient_name: str | None = None
    age: int | float | str | None = None
    gender: str | None = None
    address: str | None = None
    admission_date: str | None = None
    discharge_date: str | None = None
    ward: str | None = None
    bed_no: str | None = None
    attending_physician: str | None = None
    consulting_doctors: list[str] | str | None = None
    discharge_diagnosis: list[str] | str | None = None
    medications: list[Medication] = Field(default_factory=list)
    allergies: list[str] | str | None = None
    follow_up_appointment: str | None = None
    discharge_instructions: str | None = None
    discharge_ok: bool | None = None
    service_line: str | None = None
    source_language: str | None = None
    translation_confidence: float | None = None
    date_of_birth: str | None = None
    documents: list[DocumentRef] = Field(default_factory=list)
    labs: list[LabResult] = Field(default_factory=list)
    bill: BillSummary | None = None
    raw_by_doc_type: dict[str, Any] = Field(default_factory=dict)

    @field_validator("allergies", mode="before")
    @classmethod
    def _coerce_allergies(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str):
            return [v]
        return v

    @field_validator("discharge_diagnosis", mode="before")
    @classmethod
    def _coerce_diagnosis(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str):
            return [v]
        return v


class Finding(BaseModel):
    rule_id: RuleId | str
    severity: Severity
    message: str
    field: str | None = None
    action: FindingAction = FindingAction.FLAG
    weight_key: str | None = None
    weight: int | float | None = None


class RiskAssessment(BaseModel):
    score: float = 0.0
    level: RiskLevel = RiskLevel.LOW
    hard_guardrails_triggered: list[str] = Field(default_factory=list)
    recommendation_yaml: str | None = None
    recommendation_ui: RecommendationUI = RecommendationUI.APPROVE


class ValidationResult(BaseModel):
    patient_id: str
    trace_id: str
    findings: list[Finding] = Field(default_factory=list)
    risk: RiskAssessment = Field(default_factory=RiskAssessment)
    discharge_blocked: bool = False
    needs_hitl: bool = False
    elicitation_pending: bool = False
    completeness_score: float | None = None
    rules_version: str | None = None
    report_uris: dict[str, str] = Field(default_factory=dict)
    missing_blocking: list[str] = Field(default_factory=list)
    missing_soft: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    json_path: str | None = None
    html_path: str | None = None
    pdf_path: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class SummarySection(BaseModel):
    name: str  # patient | meds | labs | bill | instructions
    markdown: str
    seq: int


class DischargeSummary(BaseModel):
    patient_id: str
    sections: list[SummarySection] = Field(default_factory=list)
    export_uris: dict[str, str] = Field(default_factory=dict)


class RagChunk(BaseModel):
    chunk_id: str
    patient_id: str
    text: str
    source_doc: str | None = None
    score: float | None = None


class RagAnswer(BaseModel):
    answer: str
    sources: list[RagChunk] = Field(default_factory=list)
    triad: dict[str, float] = Field(default_factory=dict)
    blocked: bool = False


class PushEvent(BaseModel):
    trace_id: str
    patient_id: str
    event_type: str
    status: str
    artifact_uri: str | None = None
    ts: datetime = Field(default_factory=datetime.utcnow)


class AgentError(BaseModel):
    code: str
    message: str
    retryable: bool = False
    fallback: str | None = None
    cause: str | None = None


class PipelineContext(BaseModel):
    trace_id: str
    patient_id: str
    auth_token: str | None = None
    stage: str | None = None
