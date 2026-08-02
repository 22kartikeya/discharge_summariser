"""Summary generation — gate, MCP prompt, section stream, push."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Iterator

from fastmcp import Client

from discharge_ai.a2a_common.push import PushClient, build_push_event
from discharge_ai.domain.models import DischargeSummary, SummarySection
from discharge_ai.infra.config import get_settings
from services.mcp_clinical.server import get_mcp

SECTION_ORDER = ("patient", "meds", "labs", "bill", "instructions")


def apply_toxicity_filter(text: str) -> str:
    """RAI toxicity filter for patient-facing summary sections."""
    from discharge_ai.guardrails.toxicity import apply_toxicity_filter as _filter

    return _filter(text)


def gate_allows_summary(validation: dict[str, Any] | None) -> tuple[bool, str]:
    """HITL-2 gate: Summary only when escalation guard says clear."""
    from discharge_ai.guardrails.hitl_escalation import HITLEscalationGuard

    decision = HITLEscalationGuard().evaluate(validation)
    if decision.escalate:
        return False, ",".join(decision.reasons) or "hitl_escalation"
    return True, "ok"


async def load_summary_prompt(*, risk_level: str, audience: str) -> str:
    mcp = get_mcp()
    async with Client(mcp) as client:
        result = await client.get_prompt(
            "summary-generation-prompt",
            {"risk_level": risk_level, "audience": audience},
        )
        msg = result.messages[0].content
        return getattr(msg, "text", None) or str(msg)


def _meds_lines(case: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for med in case.get("medications") or []:
        if not isinstance(med, dict):
            continue
        name = med.get("medicine_name") or med.get("name") or "medication"
        strength = med.get("strength") or ""
        freq = med.get("frequency") or ""
        route = med.get("route") or ""
        lines.append(f"- **{name}** {strength} {freq} {route}".strip())
    return lines or ["- No discharge medications listed."]


def _labs_lines(case: dict[str, Any]) -> list[str]:
    labs = case.get("abnormal_labs") or case.get("labs") or []
    if not labs:
        return ["- No abnormal labs highlighted for follow-up."]
    lines: list[str] = []
    for lab in labs:
        if isinstance(lab, dict):
            name = lab.get("name") or lab.get("test") or "lab"
            value = lab.get("value") or lab.get("result") or ""
            lines.append(f"- **{name}**: {value}".strip())
        else:
            lines.append(f"- {lab}")
    return lines


def _bill_lines(case: dict[str, Any]) -> list[str]:
    bill = case.get("bill") or {}
    if not isinstance(bill, dict) or not bill:
        return ["- Billing details were not attached to this discharge packet."]
    status = bill.get("payment_status") or "unknown"
    total = bill.get("total_amount")
    currency = bill.get("currency") or "USD"
    bill_id = bill.get("bill_id") or ""
    parts = [f"- Bill **{bill_id}** status: **{status}**."]
    if total is not None:
        parts.append(f"- Total: {currency} {total}.")
    return parts


def build_section_markdown(
    section: str,
    *,
    case: dict[str, Any],
    prompt_preamble: str,
) -> str:
    """Deterministic patient-friendly markdown (ADK-style content unit)."""
    pid = case.get("patient_id") or ""
    name = case.get("patient_name") or "Patient"
    if section == "patient":
        dx = case.get("discharge_diagnosis") or []
        if isinstance(dx, list):
            dx_text = "; ".join(str(x) for x in dx) if dx else "Not listed"
        else:
            dx_text = str(dx)
        body = (
            f"### About you\n\n"
            f"Hello **{name}** (ID `{pid}`).\n\n"
            f"- Admission: {case.get('admission_date') or '—'}\n"
            f"- Discharge: {case.get('discharge_date') or '—'}\n"
            f"- Ward/Bed: {case.get('ward') or '—'} / {case.get('bed_no') or '—'}\n"
            f"- Attending: {case.get('attending_physician') or '—'}\n"
            f"- Diagnosis: {dx_text}\n"
            f"- Allergies: {', '.join(case.get('allergies') or []) or 'None recorded'}\n"
        )
    elif section == "meds":
        body = "### Your medications\n\n" + "\n".join(_meds_lines(case)) + "\n"
    elif section == "labs":
        body = "### Labs to know about\n\n" + "\n".join(_labs_lines(case)) + "\n"
    elif section == "bill":
        body = "### Your bill\n\n" + "\n".join(_bill_lines(case)) + "\n"
    elif section == "instructions":
        follow = case.get("follow_up_appointment") or "Follow up with your clinic as advised."
        instr = case.get("discharge_instructions") or "Take medications as prescribed."
        body = (
            "### Going home — instructions\n\n"
            f"**Follow-up:** {follow}\n\n"
            f"**Instructions:** {instr}\n"
        )
    else:
        body = f"### {section}\n\n"
    # Keep prompt preamble as hidden guidance note (not required in output)
    _ = prompt_preamble
    return apply_toxicity_filter(body)


def _chunk_text(text: str, size: int = 80) -> list[str]:
    if not text:
        return [""]
    return [text[i : i + size] for i in range(0, len(text), size)]


def iter_summary_events(
    *,
    case: dict[str, Any],
    validation: dict[str, Any],
    audience: str = "patient",
    trace_id: str,
    prompt_text: str,
    push_client: PushClient | None = None,
    skip_push: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield streaming A2A events then push summary_complete."""
    allowed, reason = gate_allows_summary(validation)
    if not allowed:
        yield {
            "event": "error",
            "error": {
                "code": "SUMMARY_REFUSED_BLOCKED",
                "message": f"Summary refused: {reason}",
                "retryable": False,
            },
            "trace_id": trace_id,
        }
        return

    risk = validation.get("risk") or {}
    risk_level = str(risk.get("level") or "Low")
    sections_out: list[SummarySection] = []

    for seq, section in enumerate(SECTION_ORDER, start=1):
        yield {"event": "section_start", "section": section, "seq": seq, "trace_id": trace_id}
        markdown = build_section_markdown(
            section, case=case, prompt_preamble=prompt_text
        )
        for delta in _chunk_text(markdown, size=120):
            yield {
                "event": "section_delta",
                "section": section,
                "text": delta,
                "trace_id": trace_id,
            }
        yield {"event": "section_end", "section": section, "trace_id": trace_id}
        sections_out.append(SummarySection(name=section, markdown=markdown, seq=seq))

    summary = DischargeSummary(
        patient_id=str(case.get("patient_id") or validation.get("patient_id") or ""),
        sections=sections_out,
        export_uris={},
    )
    payload = summary.model_dump(mode="json")
    yield {
        "event": "final",
        "summary": payload,
        "audience": audience,
        "risk_level": risk_level,
        "prompt_loaded": bool(prompt_text),
        "trace_id": trace_id,
    }

    if not skip_push:
        client = push_client or PushClient(get_settings().urls.push_webhook_url)
        event = build_push_event(
            trace_id=trace_id,
            patient_id=summary.patient_id,
            event_type="summary_complete",
            status="ok",
            artifact_uri=None,
        )
        try:
            client.send(event)
            yield {
                "event": "push_sent",
                "event_type": "summary_complete",
                "status": "ok",
                "trace_id": trace_id,
            }
        except Exception as exc:  # noqa: BLE001
            yield {
                "event": "push_failed",
                "message": str(exc),
                "trace_id": trace_id,
            }


async def aiter_summary_events(**kwargs: Any) -> AsyncIterator[dict[str, Any]]:
    for item in iter_summary_events(**kwargs):
        yield item
        await asyncio.sleep(0)


def run_summary(
    *,
    case: dict[str, Any],
    validation: dict[str, Any],
    audience: str = "patient",
    trace_id: str,
    push_client: PushClient | None = None,
    skip_push: bool = False,
) -> dict[str, Any]:
    """Collect full stream synchronously (tests / non-stream clients)."""
    risk = (validation or {}).get("risk") or {}
    risk_level = str(risk.get("level") or "Low")
    try:
        prompt_text = asyncio.run(
            load_summary_prompt(risk_level=risk_level, audience=audience)
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "error": {
                "code": "PROMPT_LOAD_FAILED",
                "message": str(exc),
                "retryable": True,
            }
        }

    events: list[dict[str, Any]] = []
    final_summary = None
    for ev in iter_summary_events(
        case=case,
        validation=validation,
        audience=audience,
        trace_id=trace_id,
        prompt_text=prompt_text,
        push_client=push_client,
        skip_push=skip_push,
    ):
        events.append(ev)
        if ev.get("event") == "error":
            return {"error": ev["error"], "events": events, "trace_id": trace_id}
        if ev.get("event") == "final":
            final_summary = ev.get("summary")

    section_names = [
        e["section"] for e in events if e.get("event") == "section_start"
    ]
    return {
        "summary": final_summary,
        "events": events,
        "section_order": section_names,
        "prompt_loaded": True,
        "push_sent": any(e.get("event") == "push_sent" for e in events),
        "trace_id": trace_id,
    }
