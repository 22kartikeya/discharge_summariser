"""Frozen Host pipeline — Monitor → Extract → Normalize → Validate → Index → Gate → Summary.

Host is a pure A2A hub (no MCP server of its own). Default backend calls sibling
agent modules in-process (lab/tests); HTTP base URLs are exposed for mesh mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from discharge_ai.domain import load_case_json
from discharge_ai.infra.config import get_settings
from discharge_ai.infra.faiss_store import FaissStore
from services.agent_extractor.graph import run_extractor
from services.agent_monitor.service import discover_documents
from services.agent_normalizer.graph import run_normalizer
from services.agent_rag.service import index_case
from services.agent_summary.service import gate_allows_summary, run_summary
from services.agent_validator.graph import run_validator

# Immutable FA5 order (acceptance: order immutable; index before gate)
PIPELINE_STAGES = (
    "monitor",
    "extract",
    "normalize",
    "validate",
    "index",
    "gate",
    "summary_or_hitl",
)


def agent_base_urls() -> dict[str, str]:
    """All agent base URLs derived from bind host + FA5 ports (env-overridable ports)."""
    s = get_settings()
    host = s.bind_host
    p = s.ports
    return {
        "monitor": f"http://{host}:{p.agent_monitor}",
        "extractor": f"http://{host}:{p.agent_extractor}",
        "normalizer": f"http://{host}:{p.agent_normalizer}",
        "validator": f"http://{host}:{p.agent_validator}",
        "summary": f"http://{host}:{p.agent_summary}",
        "rag": f"http://{host}:{p.agent_rag}",
        "host": f"http://{host}:{p.host_orchestrator}",
        "ehr": s.urls.ehr_base_url,
        "mcp_primary": s.urls.mcp_primary_url,
        "push_webhook": s.urls.push_webhook_url,
    }


DiscoverFn = Callable[..., dict[str, Any]]
ExtractFn = Callable[..., dict[str, Any]]
NormalizeFn = Callable[..., dict[str, Any]]
ValidateFn = Callable[..., dict[str, Any]]
IndexFn = Callable[..., dict[str, Any]]
SummaryFn = Callable[..., dict[str, Any]]


@dataclass
class PipelineDeps:
    """Injectable stage callables (tests / fakes)."""

    discover: DiscoverFn = field(default=discover_documents)
    extract: ExtractFn | None = None
    normalize: NormalizeFn | None = None
    validate: ValidateFn | None = None
    index: IndexFn | None = None
    summarize: SummaryFn | None = None
    faiss_store: FaissStore | None = None
    push_events: list[dict[str, Any]] = field(default_factory=list)
    skip_push: bool = False
    # When set, skip live extract/normalize Sampling and use this case after monitor
    seed_case: dict[str, Any] | None = None


def _default_extract(*, patient_id: str, files: list[dict[str, Any]], trace_id: str) -> dict[str, Any]:
    return run_extractor(patient_id=patient_id, files=files, trace_id=f"{trace_id}-extract")


def _default_normalize(*, case: dict[str, Any], trace_id: str) -> dict[str, Any]:
    return run_normalizer(case=case, trace_id=f"{trace_id}-normalize")


def _default_validate(*, case: dict[str, Any], trace_id: str, allow_elicit: bool) -> dict[str, Any]:
    return run_validator(
        case=case,
        trace_id=f"{trace_id}-validate",
        allow_elicit=allow_elicit,
        skip_push=True,  # Host records validation_complete itself after index gate path
    )


def _default_index(*, case: dict[str, Any], validation: dict[str, Any], store: FaissStore | None) -> dict[str, Any]:
    return index_case(case=case, validation=validation, store=store)


def _default_summary(*, case: dict[str, Any], validation: dict[str, Any], trace_id: str) -> dict[str, Any]:
    return run_summary(
        case=case,
        validation=validation,
        trace_id=f"{trace_id}-summary",
        skip_push=True,
    )


def load_fixture_case(patient_id: str, project_root: Path | None = None) -> dict[str, Any]:
    """Load normalized fixture used when seed_case / fixture mode is requested."""
    root = project_root or get_settings().project_root
    mapping = {
        "P1019": root / "tests" / "fixtures" / "P1019_reconciled.json",
        "P1020": root / "tests" / "fixtures" / "P1020_diego_morales.json",
        "P1021": root / "tests" / "fixtures" / "P1021_rohan_gupta.json",
        "P1022": root / "tests" / "fixtures" / "P1022_allergy_case.json",
        "P1023": root / "tests" / "fixtures" / "P1023_grace_bennett.json",
        "P1024": root / "tests" / "fixtures" / "P1024_bram_de_vries.json",
    }
    path = mapping.get(patient_id)
    if path is None or not path.exists():
        raise FileNotFoundError(f"No fixture for {patient_id}")
    case = load_case_json(path).model_dump(mode="json")
    if patient_id == "P1019":
        case["allergies"] = case.get("allergies") or ["NKDA"]
        if not case["allergies"]:
            case["allergies"] = ["NKDA"]
    return case


def process_patient(
    patient_id: str,
    *,
    trace_id: str | None = None,
    allow_elicit: bool = False,
    deps: PipelineDeps | None = None,
    use_fixture_case: bool = False,
) -> dict[str, Any]:
    """Run the frozen Host pipeline for one patient_id."""
    from discharge_ai.guardrails.logging_sink import PipelineLogger
    from discharge_ai.observability import get_tracer

    deps = deps or PipelineDeps()
    tid = trace_id or str(uuid4())
    stages_run: list[str] = []
    warnings: list[str] = []
    push_log = deps.push_events
    tracer = get_tracer()
    logger = PipelineLogger()
    logger.write(
        f"pipeline.start patient_id={patient_id}",
        trace_id=tid,
    )

    result: dict[str, Any] = {
        "trace_id": tid,
        "patient_id": patient_id,
        "pipeline_order": list(PIPELINE_STAGES),
        "stages_run": stages_run,
        "agent_urls": agent_base_urls(),
        "files": [],
        "case": None,
        "validation": None,
        "summary": None,
        "needs_hitl": False,
        "discharge_blocked": False,
        "report_uris": {},
        "indexed": False,
        "indexed_chunks": 0,
        "gate": None,
        "push_events": push_log,
        "error": None,
    }

    with tracer.span("agent.host.process", trace_id=tid, metadata={"patient_id": patient_id}):
        # 1. Monitor
        stages_run.append("monitor")
        with tracer.span("agent.monitor", trace_id=tid):
            discovered = deps.discover(patient_id=patient_id)
        if discovered.get("error"):
            result["error"] = discovered["error"]
            logger.write(f"pipeline.error {discovered['error']}", trace_id=tid)
            return result
        files = list(discovered.get("files") or [])
        result["files"] = files
        result["monitor"] = {
            "file_count": len(files),
            "root_uri": discovered.get("root_uri"),
        }

        # 2–3. Extract + Normalize (or fixture/seed shortcut after monitor proved files)
        case: dict[str, Any] | None = None
        if deps.seed_case is not None:
            case = dict(deps.seed_case)
            stages_run.append("extract")
            stages_run.append("normalize")
            warnings.append("seed_case_used_after_monitor")
            result["extract"] = {"seeded": True}
            result["normalize"] = {"seeded": True}
        elif use_fixture_case:
            case = load_fixture_case(patient_id)
            stages_run.append("extract")
            stages_run.append("normalize")
            warnings.append("fixture_case_used_after_monitor")
            result["extract"] = {"fixture": True}
            result["normalize"] = {"fixture": True}
        else:
            stages_run.append("extract")
            extract_fn = deps.extract or _default_extract
            with tracer.span("agent.extractor", trace_id=tid):
                extracted = extract_fn(patient_id=patient_id, files=files, trace_id=tid)
            if extracted.get("error"):
                result["error"] = extracted["error"]
                result["extract"] = extracted
                return result
            case = extracted.get("case") or {}
            result["extract"] = {"warnings": extracted.get("warnings") or []}

            stages_run.append("normalize")
            normalize_fn = deps.normalize or _default_normalize
            with tracer.span("agent.normalizer", trace_id=tid):
                normalized = normalize_fn(case=case, trace_id=tid)
            if normalized.get("error"):
                result["error"] = normalized["error"]
                result["normalize"] = normalized
                return result
            case = normalized.get("case") or case
            result["normalize"] = {
                "source_language": normalized.get("source_language"),
                "translation_confidence": normalized.get("translation_confidence"),
                "sampling_used": normalized.get("sampling_used"),
            }

        assert case is not None
        case["patient_id"] = case.get("patient_id") or patient_id
        result["case"] = case

        # 4. Validate (+ Reporter inside validator)
        stages_run.append("validate")
        validate_fn = deps.validate or _default_validate
        with tracer.span("agent.validator", trace_id=tid):
            validated = validate_fn(case=case, trace_id=tid, allow_elicit=allow_elicit)
        if validated.get("error"):
            result["error"] = validated["error"]
            result["validate"] = validated
            return result
        validation = validated.get("result") or {}
        result["validation"] = validation
        result["report_uris"] = dict(validation.get("report_uris") or {})
        result["needs_hitl"] = bool(validation.get("needs_hitl"))
        result["discharge_blocked"] = bool(validation.get("discharge_blocked"))
        push_log.append(
            {
                "event_type": "validation_complete",
                "trace_id": tid,
                "patient_id": patient_id,
                "status": (
                    "blocked"
                    if validation.get("discharge_blocked")
                    else "needs_hitl"
                    if validation.get("needs_hitl")
                    else "ok"
                ),
                "artifact_uri": (validation.get("report_uris") or {}).get("json"),
            }
        )

        # 5. Index RAG — BEFORE HITL-2 gate (acceptance)
        stages_run.append("index")
        index_fn = deps.index or _default_index
        with tracer.span("agent.rag.index", trace_id=tid):
            indexed = index_fn(
                case=case, validation=validation, store=deps.faiss_store
            )
        result["indexed"] = bool(indexed.get("indexed_chunks", 0) > 0)
        result["indexed_chunks"] = int(indexed.get("indexed_chunks") or 0)
        result["index"] = indexed

        # 6. HITL-2 Gate
        stages_run.append("gate")
        with tracer.span("guardrail.hitl_escalation", trace_id=tid) as gate_span:
            allowed, reason = gate_allows_summary(validation)
            gate_span.output = {"allow_summary": allowed, "reason": reason}
            if not allowed:
                gate_span.status = "escalated"
        result["gate"] = {"allow_summary": allowed, "reason": reason}
        if not allowed:
            stages_run.append("summary_or_hitl")
            result["needs_hitl"] = True
            result["summary"] = None
            result["status"] = "needs_hitl"
            result["warnings"] = warnings
            logger.write(
                f"pipeline.hitl_escalation patient_id={patient_id} reason={reason}",
                trace_id=tid,
            )
            return result

        # 7. Summary (only if gate open)
        stages_run.append("summary_or_hitl")
        summarize_fn = deps.summarize or _default_summary
        with tracer.span("agent.summary", trace_id=tid):
            summarized = summarize_fn(case=case, validation=validation, trace_id=tid)
        if summarized.get("error"):
            result["error"] = summarized["error"]
            result["status"] = "summary_failed"
            result["warnings"] = warnings
            return result
        result["summary"] = summarized.get("summary")
        result["status"] = "ok"
        push_log.append(
            {
                "event_type": "summary_complete",
                "trace_id": tid,
                "patient_id": patient_id,
                "status": "ok",
                "artifact_uri": None,
            }
        )
        result["warnings"] = warnings
        logger.write(
            f"pipeline.complete patient_id={patient_id} status=ok",
            trace_id=tid,
        )
        return result

    # unreachable — kept for type checkers if with-block structure changes
    return result
