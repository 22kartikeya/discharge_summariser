"""Discharge AI — HITL Streamlit Dashboard (:8501).

Five FA5 Table 13 pages. Business rules stay in agents; this UI only orchestrates calls.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from services.hitl_dashboard import bridge
from services.hitl_dashboard.state import (
    PAGES,
    PATIENTS,
    append_feedback,
    ensure_session_defaults,
    risk_badge_class,
)
from services.hitl_dashboard.styles import inject_styles, page_header_html


def _cfg() -> None:
    st.set_page_config(
        page_title="Discharge AI · HITL",
        page_icon="DA",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def _page_header(title: str, lede: str) -> None:
    st.markdown(page_header_html(title, lede), unsafe_allow_html=True)


def _sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
              <div class="brand-kicker">FA5 Capstone</div>
              <div class="brand-title">Discharge AI</div>
              <div class="brand-sub">Human-in-the-loop review · :8501</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        patient = st.selectbox(
            "Patient",
            PATIENTS,
            index=PATIENTS.index(st.session_state.patient_id)
            if st.session_state.patient_id in PATIENTS
            else 0,
        )
        if patient != st.session_state.patient_id:
            st.session_state.patient_id = patient
            st.session_state.pipeline_result = None
            st.session_state.rag_history = []

        page = st.radio(
            "Workspace",
            list(PAGES),
            index=list(PAGES).index(st.session_state.page)
            if st.session_state.page in PAGES
            else 0,
        )
        st.session_state.page = page

        st.markdown("---")
        st.caption("Observability")
        st.session_state.langfuse_trace_url = st.text_input(
            "LangFuse trace URL",
            value=st.session_state.langfuse_trace_url,
            placeholder="https://cloud.langfuse.com/… (optional)",
        )
        if st.session_state.trace_id:
            st.caption(f"trace_id · `{st.session_state.trace_id}`")
    return page


def _hero() -> None:
    pid = st.session_state.patient_id
    val = st.session_state.validation or {}
    risk = (val.get("risk") or {}) if val else {}
    level = risk.get("level") or "—"
    blocked = bool(val.get("discharge_blocked")) if val else False
    hitl = bool(val.get("needs_hitl")) if val else False
    if blocked:
        gate_label, gate_cls = "Blocked", "bad"
    elif hitl:
        gate_label, gate_cls = "Needs HITL", "warn"
    elif val:
        gate_label, gate_cls = "Clear", "ok"
    else:
        gate_label, gate_cls = "Idle", "sea"

    stages = (st.session_state.pipeline_result or {}).get("stages_run") or []
    rail = "".join(
        f'<span class="pipeline-step {"done" if s in stages else ""}">{s}</span>'
        for s in (
            "monitor",
            "extract",
            "normalize",
            "validate",
            "index",
            "gate",
            "summary_or_hitl",
        )
    )

    st.markdown(
        f"""
        <div class="hero-strip">
          <div class="stat-tile"><div class="stat-label">Patient</div><div class="stat-value sea">{pid}</div></div>
          <div class="stat-tile"><div class="stat-label">Risk</div><div class="stat-value {gate_cls if level!="—" else "sea"}">{level}</div></div>
          <div class="stat-tile"><div class="stat-label">Gate</div><div class="stat-value {gate_cls}">{gate_label}</div></div>
          <div class="stat-tile"><div class="stat-label">Indexed</div><div class="stat-value sea">{"Yes" if (st.session_state.pipeline_result or {}).get("indexed") else "—"}</div></div>
        </div>
        <div class="pipeline-rail">{rail}</div>
        """,
        unsafe_allow_html=True,
    )


def _sync_from_pipeline(out: dict[str, Any]) -> None:
    st.session_state.pipeline_result = out
    st.session_state.trace_id = out.get("trace_id")
    st.session_state.case = out.get("case")
    st.session_state.validation = out.get("validation")
    st.session_state.summary = out.get("summary")
    st.session_state.last_error = out.get("error")


def page_documents() -> None:
    _page_header(
        "Document Viewer",
        "Review discharge / lab / bill packets under MCP Roots, then run the Host pipeline.",
    )

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        use_fixture = st.toggle("Lab mode · fixture case after Monitor", value=True)
        if st.button("Process patient", type="primary", use_container_width=True):
            with st.spinner("Running frozen Host pipeline…"):
                try:
                    out = bridge.run_host_pipeline(
                        st.session_state.patient_id, use_fixture=use_fixture
                    )
                    _sync_from_pipeline(out)
                    if out.get("error"):
                        st.error(out["error"])
                    else:
                        st.success(
                            f"Pipeline complete · status `{out.get('status')}` · "
                            f"indexed={out.get('indexed')}"
                        )
                except Exception as exc:  # noqa: BLE001
                    st.session_state.last_error = str(exc)
                    st.error(str(exc))

    with col_b:
        discovered = bridge.list_patient_documents(st.session_state.patient_id)
        files = discovered.get("files") or []
        langs = sorted(
            {
                str(f.get("language_hint") or "en")
                for f in files
                if isinstance(f, dict)
            }
            or {"en"}
        )
        badges = " ".join(
            f'<span class="badge badge-sea">{lang.upper()}</span>' for lang in langs
        )
        st.markdown(
            f'<div class="panel"><div class="panel-title">Packet</div>{badges}'
            f'<p style="margin-top:0.75rem">{len(files)} file(s) under Roots</p></div>',
            unsafe_allow_html=True,
        )

    if not files:
        st.info("No files discovered for this patient yet. Seed data and retry.")
        return

    by_type: dict[str, list[dict[str, Any]]] = {"discharge": [], "lab": [], "bill": []}
    for f in files:
        if not isinstance(f, dict):
            continue
        dt = str(f.get("doc_type") or "discharge").lower()
        if dt not in by_type:
            dt = "discharge"
        by_type[dt].append(f)

    tabs = st.tabs(["Discharge", "Lab", "Bill"])
    for tab, key in zip(tabs, ("discharge", "lab", "bill"), strict=True):
        with tab:
            items = by_type.get(key) or []
            if not items:
                st.write("No documents of this type.")
                continue
            labels = [str(i.get("path") or i.get("uri") or i) for i in items]
            pick = st.selectbox(f"{key} file", labels, key=f"doc_{key}")
            preview = bridge.read_doc_preview(pick)
            case = st.session_state.case
            if case and key == "discharge":
                st.markdown(
                    '<div class="panel"><div class="panel-title">Structured preview</div></div>',
                    unsafe_allow_html=True,
                )
                c1, c2, c3 = st.columns(3)
                c1.write(f"**Name:** {case.get('patient_name')}")
                c2.write(f"**Ward:** {case.get('ward')} / {case.get('bed_no')}")
                c3.write(f"**Dx:** {case.get('discharge_diagnosis')}")
            st.markdown(
                f'<div class="doc-preview">{_html_escape(preview)}</div>',
                unsafe_allow_html=True,
            )


def _html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def page_validation() -> None:
    _page_header(
        "Validation Report",
        "Findings and risk from the Validator agent — not recomputed in Streamlit.",
    )

    val = st.session_state.validation
    if not val:
        st.warning("Run **Process patient** on Document Viewer first.")
        return

    risk = val.get("risk") or {}
    level = str(risk.get("level") or "—")
    st.markdown(
        f"""
        <div class="panel">
          <span class="badge {risk_badge_class(level)}">Risk {level}</span>
          <span class="badge badge-mute">score {risk.get("score", "—")}</span>
          <span class="badge {"badge-bad" if val.get("discharge_blocked") else "badge-ok"}">
            {"discharge blocked" if val.get("discharge_blocked") else "not blocked"}
          </span>
          <span class="badge {"badge-warn" if val.get("needs_hitl") else "badge-ok"}">
            {"needs HITL" if val.get("needs_hitl") else "auto path"}
          </span>
          <p style="margin-top:0.9rem">
            rules_version · <code>{val.get("rules_version") or "—"}</code>
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uris = val.get("report_uris") or {}
    if uris:
        st.markdown("#### Audit artifacts")
        for kind, uri in uris.items():
            st.write(f"- **{kind}:** `{uri}`")

    findings = val.get("findings") or []
    st.markdown(f"#### Findings ({len(findings)})")
    if not findings:
        st.success("No findings — chart looks clean.")
    for f in findings:
        sev = str(f.get("severity") or "Info").lower()
        cls = "critical" if sev == "critical" else "warning" if sev == "warning" else ""
        st.markdown(
            f'<div class="finding {cls}"><strong>{f.get("rule_id")}</strong> · '
            f'{f.get("severity")} / {f.get("action")}<br/>{_html_escape(str(f.get("message") or ""))}</div>',
            unsafe_allow_html=True,
        )

    soft = val.get("missing_soft") or []
    blocking = val.get("missing_blocking") or []
    if soft or blocking:
        c1, c2 = st.columns(2)
        c1.markdown("**Soft gaps (HITL-1)**")
        c1.write(soft or "—")
        c2.markdown("**Blocking gaps**")
        c2.write(blocking or "—")


def page_corrections() -> None:
    _page_header(
        "HITL Corrections",
        "Edit the case, answer soft elicitations, approve, save feedback, and re-run validation.",
    )

    case = st.session_state.case or bridge.load_working_case(st.session_state.patient_id)
    st.session_state.case = case

    with st.expander("Demographics & soft fields", expanded=True):
        c1, c2 = st.columns(2)
        case["patient_name"] = c1.text_input("Patient name", value=str(case.get("patient_name") or ""))
        case["address"] = c2.text_input("Address", value=str(case.get("address") or ""))
        case["follow_up_appointment"] = st.text_input(
            "Follow-up appointment",
            value=str(case.get("follow_up_appointment") or ""),
        )
        case["attending_physician"] = st.text_input(
            "Attending physician",
            value=str(case.get("attending_physician") or ""),
        )
        allergies = case.get("allergies") or []
        if isinstance(allergies, list):
            allergy_text = ", ".join(str(a) for a in allergies)
        else:
            allergy_text = str(allergies)
        allergy_text = st.text_input("Allergies (comma-separated)", value=allergy_text)
        case["allergies"] = [a.strip() for a in allergy_text.split(",") if a.strip()]

    st.markdown("#### Medications")
    meds = case.get("medications") or []
    rows = []
    for m in meds:
        if isinstance(m, dict):
            rows.append(
                {
                    "medicine_name": m.get("medicine_name") or m.get("name") or "",
                    "strength": m.get("strength") or "",
                    "frequency": m.get("frequency") or "",
                    "route": m.get("route") or "",
                }
            )
    edited = st.data_editor(
        pd.DataFrame(rows or [{"medicine_name": "", "strength": "", "frequency": "", "route": ""}]),
        num_rows="dynamic",
        use_container_width=True,
        key="meds_editor",
    )
    case["medications"] = edited.to_dict(orient="records")

    st.markdown("#### HITL-1 elicitation answers")
    val = st.session_state.validation or {}
    soft = list(val.get("missing_soft") or [])
    elicit_answers: dict[str, Any] = {}
    if soft:
        st.info(f"Soft gaps from last validation: {', '.join(soft)}")
        for field in soft:
            elicit_answers[field] = st.text_input(f"Elicit · {field}", key=f"elicit_{field}")
    else:
        st.caption("No soft gaps on last validation — optional fill-ins still merge on re-run if you edit above.")

    st.session_state.risk_override = st.selectbox(
        "Risk override (reviewer note)",
        ["Keep model", "Force Low (document reason)", "Force HITL"],
        index=["Keep model", "Force Low (document reason)", "Force HITL"].index(
            st.session_state.risk_override
        )
        if st.session_state.risk_override
        in {"Keep model", "Force Low (document reason)", "Force HITL"}
        else 0,
    )
    st.session_state.approval_note = st.text_area(
        "Approval / correction note",
        value=st.session_state.approval_note,
        height=90,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Save feedback", use_container_width=True):
            path = append_feedback(
                {
                    "patient_id": st.session_state.patient_id,
                    "trace_id": st.session_state.trace_id,
                    "approval_note": st.session_state.approval_note,
                    "risk_override": st.session_state.risk_override,
                    "case_snapshot": case,
                }
            )
            st.success(f"Appended to `{path}`")
    with c2:
        if st.button("Re-run validation", type="primary", use_container_width=True):
            with st.spinner("Calling Validator agent…"):
                # Merge non-empty elicit answers into case first
                for k, v in elicit_answers.items():
                    if v and str(v).strip():
                        case[k] = v
                answers = {k: v for k, v in elicit_answers.items() if v and str(v).strip()} or None
                out = bridge.revalidate_case(case, elicit_answers=answers)
                if out.get("error"):
                    st.error(out["error"])
                else:
                    st.session_state.case = out.get("case") or case
                    st.session_state.validation = out.get("result")
                    # Re-index after corrections so RAG stays current during HITL-2
                    bridge.ensure_indexed(
                        st.session_state.case, st.session_state.validation
                    )
                    if st.session_state.pipeline_result:
                        st.session_state.pipeline_result["validation"] = st.session_state.validation
                        st.session_state.pipeline_result["indexed"] = True
                    st.success("Validation re-run complete · FAISS re-indexed")
                    append_feedback(
                        {
                            "patient_id": st.session_state.patient_id,
                            "action": "rerun_validation",
                            "validation": st.session_state.validation,
                        }
                    )
    with c3:
        if st.button("Generate summary if clear", use_container_width=True):
            if not st.session_state.validation:
                st.warning("Validate first.")
            else:
                out = bridge.maybe_summarize(case, st.session_state.validation)
                if out.get("error"):
                    st.error(out["error"])
                else:
                    st.session_state.summary = out.get("summary")
                    st.success("Summary ready — open Discharge Summary page")


def page_rag() -> None:
    _page_header(
        "RAG Q&A",
        "Grounded answers anytime after indexing — including mid HITL-2 review.",
    )

    case = st.session_state.case
    if st.button("Ensure FAISS index for patient"):
        if not case:
            case = bridge.load_working_case(st.session_state.patient_id)
            st.session_state.case = case
        out = bridge.ensure_indexed(case, st.session_state.validation)
        st.success(f"Indexed {out.get('indexed_chunks')} chunks")

    q = st.chat_input("Ask about this patient's chart")
    if q:
        with st.spinner("Retrieval → augment → generate → reflect…"):
            if not st.session_state.rag_session_id:
                from uuid import uuid4

                st.session_state.rag_session_id = str(uuid4())
            out = bridge.ask_rag(
                st.session_state.patient_id,
                q,
                session_id=st.session_state.rag_session_id,
            )
            answer = None
            if out.get("answer"):
                answer = out["answer"].get("answer") if isinstance(out["answer"], dict) else out["answer"]
            elif out.get("error"):
                answer = f"[{out['error'].get('code')}] {out['error'].get('message')}"
            st.session_state.rag_history.append({"q": q, "a": answer, "raw": out})

    for turn in st.session_state.rag_history:
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            st.write(turn.get("a") or "—")
            raw = turn.get("raw") or {}
            if isinstance(raw.get("answer"), dict) and raw["answer"].get("triad"):
                st.caption(f"Triad · {raw['answer']['triad']}")


def page_summary() -> None:
    _page_header(
        "Discharge Summary",
        "Patient-friendly summary for auto-approved cases only (FA5 Table 13).",
    )

    summary = st.session_state.summary
    val = st.session_state.validation or {}
    if val and (val.get("discharge_blocked") or val.get("needs_hitl")) and not summary:
        st.warning(
            "HITL-2 gate is closed — Summary Generator will not run until the case is clear. "
            "Use Corrections → re-run validation."
        )
        return

    if not summary:
        st.info("No summary yet. Process a Low-risk patient (e.g. P1019) or generate after a clean re-run.")
        return

    sections = summary.get("sections") or []
    for sec in sections:
        with st.container():
            st.markdown(f"### {sec.get('name', '').title()}")
            st.markdown(sec.get("markdown") or "")

    export = {
        "patient_id": summary.get("patient_id"),
        "sections": sections,
        "trace_id": st.session_state.trace_id,
    }
    st.download_button(
        "Export summary JSON",
        data=json.dumps(export, indent=2),
        file_name=f"{summary.get('patient_id')}_summary.json",
        mime="application/json",
    )
    md = "\n\n".join(
        f"## {s.get('name')}\n\n{s.get('markdown')}" for s in sections
    )
    st.download_button(
        "Export summary Markdown",
        data=md,
        file_name=f"{summary.get('patient_id')}_summary.md",
        mime="text/markdown",
    )


def main() -> None:
    _cfg()
    inject_styles()
    ensure_session_defaults()
    page = _sidebar()
    _hero()

    if page == "Document Viewer":
        page_documents()
    elif page == "Validation Report":
        page_validation()
    elif page == "HITL Corrections":
        page_corrections()
    elif page == "RAG Q&A":
        page_rag()
    else:
        page_summary()


if __name__ == "__main__":
    main()
