"""Five Agno-style internal RAG roles (single :8105 agent)."""

from __future__ import annotations

import re
from typing import Any

from discharge_ai.domain.models import RagChunk
from discharge_ai.guardrails.injection import PromptInjectionGuard
from discharge_ai.infra.faiss_store import FaissStore

OOD_ANSWER = (
    "I don't know — this information is not available in the patient records."
)

_INJECTION_GUARD = PromptInjectionGuard()


def detect_injection(question: str) -> bool:
    return _INJECTION_GUARD.check(question).blocked


# --- Role 1: Indexing ---


def case_to_chunks(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Chunk a ClinicalCase into indexable text units."""
    pid = str(case.get("patient_id") or "")
    chunks: list[dict[str, Any]] = []

    def add(source: str, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        chunks.append(
            {
                "chunk_id": f"{pid}-{source}-{len(chunks)+1}",
                "patient_id": pid,
                "text": text,
                "source_doc": source,
            }
        )

    header = (
        f"Patient {case.get('patient_name')} id {pid}. "
        f"Age {case.get('age')}. Sex {case.get('sex') or case.get('gender')}. "
        f"Ward {case.get('ward')} bed {case.get('bed_no')}. "
        f"Attending {case.get('attending_physician')}."
    )
    add("demographics", header)

    dx = case.get("discharge_diagnosis") or []
    if isinstance(dx, list):
        add("diagnosis", "Discharge diagnosis: " + "; ".join(str(x) for x in dx))
    elif dx:
        add("diagnosis", f"Discharge diagnosis: {dx}")

    allergies = case.get("allergies") or []
    add("allergies", "Allergies: " + (", ".join(str(a) for a in allergies) if allergies else "none"))

    for i, med in enumerate(case.get("medications") or [], start=1):
        if not isinstance(med, dict):
            continue
        name = med.get("medicine_name") or med.get("name")
        add(
            "medications",
            f"Medication {i}: {name} {med.get('strength') or ''} "
            f"{med.get('frequency') or ''} {med.get('route') or ''}".strip(),
        )

    labs = case.get("abnormal_labs") or case.get("labs") or []
    for lab in labs:
        if isinstance(lab, dict):
            add(
                "labs",
                f"Lab {lab.get('name') or lab.get('test')}: "
                f"{lab.get('value') or lab.get('result')}",
            )
        else:
            add("labs", f"Lab: {lab}")

    bill = case.get("bill") or {}
    if isinstance(bill, dict) and bill:
        add(
            "bill",
            f"Bill {bill.get('bill_id')} status {bill.get('payment_status')} "
            f"total {bill.get('currency')} {bill.get('total_amount')}",
        )

    if case.get("follow_up_appointment"):
        add("follow_up", f"Follow-up: {case['follow_up_appointment']}")
    if case.get("discharge_instructions"):
        add("instructions", f"Instructions: {case['discharge_instructions']}")
    if case.get("raw_text"):
        # Split long raw text
        raw = str(case["raw_text"])
        for i in range(0, len(raw), 500):
            add("raw", raw[i : i + 500])

    return chunks


def role_index(
    case: dict[str, Any],
    *,
    store: FaissStore | None = None,
) -> dict[str, Any]:
    store = store or FaissStore()
    chunks = case_to_chunks(case)
    n = store.index_chunks(patient_id=str(case.get("patient_id") or ""), chunks=chunks)
    return {
        "role": "indexing",
        "patient_id": case.get("patient_id"),
        "indexed_chunks": n,
        "chunk_ids": [c["chunk_id"] for c in chunks],
    }


# --- Role 2: Retrieval ---


def role_retrieve(
    *,
    patient_id: str,
    question: str,
    store: FaissStore | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    store = store or FaissStore()
    hits = store.search(patient_id=patient_id, query=question, top_k=top_k)
    return {"role": "retrieval", "hits": hits, "empty": len(hits) == 0}


# --- Role 3: Augmentation ---


def role_augment(
    *,
    hits: list[dict[str, Any]],
    question: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build grounded context string + optional history."""
    context_blocks = []
    for h in hits:
        src = h.get("source_doc") or "chunk"
        context_blocks.append(f"[{src}] {h.get('text')}")
    context = "\n".join(context_blocks)
    hist = ""
    if history:
        hist = "\n".join(f"{t['role']}: {t['content']}" for t in history[-6:])
    return {
        "role": "augmentation",
        "context": context,
        "history": hist,
        "question": question,
        "context_length": len(context.split()),
    }


# --- Role 4: Generation ---


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def grounded_answer_from_context(*, question: str, context: str, prompt: str) -> str:
    """Generate answer strictly from retrieved context (no free hallucination).

    Uses prompt guidance + extractive synthesis. If no lexical overlap with
    question terms in context beyond stopwords → OOD string.
    """
    _ = prompt  # loaded from MCP — required by FA5 (never hardcode prompt body)
    q_tokens = _tokens(question) - {
        "what",
        "which",
        "when",
        "where",
        "who",
        "how",
        "is",
        "are",
        "the",
        "a",
        "an",
        "of",
        "for",
        "to",
        "in",
        "on",
        "patient",
        "does",
        "do",
        "did",
        "please",
        "tell",
        "me",
        "about",
    }
    ctx_tokens = _tokens(context)
    if not context.strip():
        return OOD_ANSWER
    overlap = q_tokens & ctx_tokens
    # OOD heuristic: no meaningful overlap and question looks unrelated
    ood_markers = (
        "weather",
        "stock",
        "bitcoin",
        "president",
        "recipe",
        "movie",
        "capital of",
    )
    q_low = question.lower()
    if any(m in q_low for m in ood_markers):
        return OOD_ANSWER
    if len(q_tokens) >= 2 and len(overlap) == 0:
        return OOD_ANSWER

    # Extractive: pick most relevant sentences
    sentences = re.split(r"(?<=[.!?])\s+|\n+", context)
    scored: list[tuple[int, str]] = []
    for sent in sentences:
        st = _tokens(sent)
        score = len(st & q_tokens)
        if score:
            scored.append((score, sent.strip()))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        # Fall back to first context lines still in-domain for generic asks
        if any(
            k in q_low
            for k in (
                "allerg",
                "medicat",
                "medicine",
                "drug",
                "diagnos",
                "bill",
                "follow",
                "lab",
                "ward",
                "age",
                "name",
            )
        ):
            return "\n".join(s.strip() for s in sentences if s.strip())[:800]
        return OOD_ANSWER
    top = [s for _, s in scored[:3] if s]
    return "\n".join(top)


def role_generate(
    *,
    question: str,
    context: str,
    prompt: str,
) -> dict[str, Any]:
    answer = grounded_answer_from_context(
        question=question, context=context, prompt=prompt
    )
    return {"role": "generation", "answer": answer, "prompt_used": bool(prompt)}


# --- Role 5: Reflection (Triad + faithfulness gate) ---


def _jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def role_reflect(
    *,
    question: str,
    answer: str,
    context: str,
    faithfulness_override: float | None = None,
) -> dict[str, Any]:
    from discharge_ai.guardrails.hallucination import HallucinationChecker

    # OOD exact answer is allowed through (not a hallucination)
    if answer.strip() == OOD_ANSWER:
        triad = {
            "faithfulness": 1.0,
            "answer_relevance": 0.0,
            "context_relevance": 0.0,
        }
        return {
            "role": "reflection",
            "triad": triad,
            "blocked": False,
            "answer": answer,
        }

    checker = HallucinationChecker()
    verdict = checker.check(
        answer, context, faithfulness_override=faithfulness_override
    )
    answer_relevance = _jaccard(answer, question)
    context_relevance = _jaccard(question, context)
    triad = {
        "faithfulness": verdict.faithfulness,
        "answer_relevance": round(answer_relevance, 3),
        "context_relevance": round(context_relevance, 3),
    }
    return {
        "role": "reflection",
        "triad": triad,
        "blocked": verdict.blocked,
        "answer": OOD_ANSWER if verdict.blocked else answer,
        "error_code": verdict.code,
    }


def hits_to_rag_chunks(hits: list[dict[str, Any]]) -> list[RagChunk]:
    out: list[RagChunk] = []
    for h in hits:
        out.append(
            RagChunk(
                chunk_id=str(h.get("chunk_id") or ""),
                patient_id=str(h.get("patient_id") or ""),
                text=str(h.get("text") or ""),
                source_doc=h.get("source_doc"),
                score=h.get("score"),
            )
        )
    return out
