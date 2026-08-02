"""RAG orchestration — index + ask across five Agno-style roles."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from fastmcp import Client

from discharge_ai.domain.models import RagAnswer
from discharge_ai.infra.faiss_store import FaissStore
from discharge_ai.infra.rag_session import RagSessionStore
from services.agent_rag.roles import (
    OOD_ANSWER,
    detect_injection,
    hits_to_rag_chunks,
    role_augment,
    role_generate,
    role_index,
    role_reflect,
    role_retrieve,
)
from services.mcp_clinical.server import get_mcp


async def _load_rag_prompt(context_length: str = "2000") -> str:
    mcp = get_mcp()
    async with Client(mcp) as client:
        result = await client.get_prompt(
            "rag-answer-prompt",
            {"context_length": context_length},
        )
        msg = result.messages[0].content
        return getattr(msg, "text", None) or str(msg)


def index_case(
    *,
    case: dict[str, Any],
    validation: dict[str, Any] | None = None,
    store: FaissStore | None = None,
) -> dict[str, Any]:
    """Index after validate/report — including blocked cases."""
    _ = validation  # optional artifact; indexing not gated on risk
    result = role_index(case, store=store)
    return {
        "indexed_chunks": result["indexed_chunks"],
        "patient_id": result["patient_id"],
        "roles_used": ["indexing"],
        "blocked_case_indexed": bool(
            validation and (validation.get("discharge_blocked") or validation.get("needs_hitl"))
        ),
    }


def iter_ask_events(
    *,
    patient_id: str,
    question: str,
    session_id: str | None = None,
    store: FaissStore | None = None,
    sessions: RagSessionStore | None = None,
    prompt_text: str,
    faithfulness_override: float | None = None,
    trace_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    from discharge_ai.observability import get_tracer

    sid = session_id or str(uuid4())
    tid = trace_id or sid
    store = store or FaissStore()
    sessions = sessions or RagSessionStore()
    tracer = get_tracer()

    with tracer.span("guardrail.injection", trace_id=tid, metadata={"patient_id": patient_id}):
        blocked = detect_injection(question)
    if blocked:
        yield {
            "event": "error",
            "error": {
                "code": "INJECTION_BLOCKED",
                "message": "Question blocked by injection guard",
                "retryable": False,
            },
        }
        return

    if not store.has_index(patient_id):
        yield {
            "event": "error",
            "error": {
                "code": "INDEX_EMPTY",
                "message": f"No FAISS index for patient {patient_id}",
                "retryable": False,
            },
        }
        return

    history = sessions.recent_turns(sid)
    with tracer.span("agent.rag.retrieval", trace_id=tid):
        retrieved = role_retrieve(
            patient_id=patient_id, question=question, store=store
        )
    hits = retrieved["hits"]
    aug = role_augment(hits=hits, question=question, history=history)
    with tracer.span("agent.rag.generation", trace_id=tid):
        gen = role_generate(
            question=question, context=aug["context"], prompt=prompt_text
        )
    with tracer.span("guardrail.hallucination", trace_id=tid) as span:
        reflected = role_reflect(
            question=question,
            answer=gen["answer"],
            context=aug["context"],
            faithfulness_override=faithfulness_override,
        )
        span.output = reflected.get("triad")
        if reflected.get("blocked"):
            span.status = "blocked"

    answer_text = reflected["answer"]
    # Stream tokens
    for i in range(0, len(answer_text), 24):
        yield {"event": "token", "text": answer_text[i : i + 24]}

    sources = [c.model_dump(mode="json") for c in hits_to_rag_chunks(hits)]
    yield {"event": "sources", "sources": sources}
    yield {"event": "metrics", "triad": reflected["triad"]}

    if reflected.get("blocked"):
        yield {
            "event": "error",
            "error": {
                "code": "HALLUCINATION_BLOCKED",
                "message": "faithfulness < 0.7",
                "retryable": False,
            },
            "triad": reflected["triad"],
            "answer": OOD_ANSWER,
        }
        # Still record turn with refused answer
        sessions.add_turn(
            session_id=sid, patient_id=patient_id, role="user", content=question
        )
        sessions.add_turn(
            session_id=sid,
            patient_id=patient_id,
            role="assistant",
            content=OOD_ANSWER,
        )
        return

    rag = RagAnswer(
        answer=answer_text,
        sources=hits_to_rag_chunks(hits),
        triad=reflected["triad"],
        blocked=False,
    )
    yield {
        "event": "final",
        "answer": rag.model_dump(mode="json"),
        "session_id": sid,
        "roles_used": [
            "retrieval",
            "augmentation",
            "generation",
            "reflection",
        ],
        "prompt_loaded": bool(prompt_text),
        "ood": answer_text.strip() == OOD_ANSWER,
    }
    sessions.add_turn(
        session_id=sid, patient_id=patient_id, role="user", content=question
    )
    sessions.add_turn(
        session_id=sid, patient_id=patient_id, role="assistant", content=answer_text
    )


def run_ask(
    *,
    patient_id: str,
    question: str,
    session_id: str | None = None,
    store: FaissStore | None = None,
    sessions: RagSessionStore | None = None,
    vector_root: Path | None = None,
    faithfulness_override: float | None = None,
) -> dict[str, Any]:
    if vector_root is not None:
        store = store or FaissStore(root=vector_root)
    try:
        prompt_text = asyncio.run(_load_rag_prompt())
    except Exception as exc:  # noqa: BLE001
        return {
            "error": {
                "code": "PROMPT_LOAD_FAILED",
                "message": str(exc),
                "retryable": True,
            }
        }

    events: list[dict[str, Any]] = []
    final = None
    for ev in iter_ask_events(
        patient_id=patient_id,
        question=question,
        session_id=session_id,
        store=store,
        sessions=sessions,
        prompt_text=prompt_text,
        faithfulness_override=faithfulness_override,
    ):
        events.append(ev)
        if ev.get("event") == "error" and ev.get("error", {}).get("code") != "HALLUCINATION_BLOCKED":
            # INJECTION / INDEX_EMPTY
            if "answer" not in ev:
                return {"error": ev["error"], "events": events}
        if ev.get("event") == "final":
            final = ev
        if ev.get("event") == "error" and ev.get("error", {}).get("code") == "HALLUCINATION_BLOCKED":
            return {
                "error": ev["error"],
                "answer": {"answer": OOD_ANSWER, "blocked": True, "triad": ev.get("triad")},
                "events": events,
            }

    if final is None and events and events[-1].get("event") == "error":
        return {"error": events[-1]["error"], "events": events}

    return {
        "answer": final.get("answer") if final else None,
        "session_id": final.get("session_id") if final else session_id,
        "roles_used": final.get("roles_used") if final else [],
        "prompt_loaded": bool(final and final.get("prompt_loaded")),
        "ood": bool(final and final.get("ood")),
        "events": events,
    }
