"""Embedding helpers — Bedrock live or deterministic hash (tests / offline)."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Sequence

import numpy as np


def embed_mode() -> str:
    """hash | live — RAG_EMBED_MODE overrides; default hash unless explicitly live."""
    override = (os.getenv("RAG_EMBED_MODE") or "").strip().lower()
    if override in {"hash", "live"}:
        return override
    # Prefer hash for deterministic local tests; live when asked
    if (os.getenv("LLM_MODE") or "").strip().lower() == "live" and (
        os.getenv("RAG_USE_LIVE_EMBEDDINGS") or ""
    ).strip().lower() in {"1", "true", "yes"}:
        return "live"
    return "hash"


def _hash_vec(text: str, dim: int = 384) -> list[float]:
    """Stable pseudo-embedding from token hashes (unit-norm)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower()) or ["empty"]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        # Mix multiple bytes into indices
        for i in range(0, min(len(digest), 32), 4):
            idx = int.from_bytes(digest[i : i + 2], "little") % dim
            sign = 1.0 if digest[i + 2] % 2 == 0 else -1.0
            mag = (digest[i + 3] + 1) / 256.0
            vec[idx] += sign * mag
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def embed_texts(texts: Sequence[str], *, dim: int = 384) -> list[list[float]]:
    mode = embed_mode()
    if mode == "live":
        from discharge_ai.infra.llm import get_embeddings

        emb = get_embeddings()
        vectors = emb.embed_documents(list(texts))
        return [list(map(float, v)) for v in vectors]
    return [_hash_vec(t, dim=dim) for t in texts]


def embed_query(text: str, *, dim: int = 384) -> list[float]:
    mode = embed_mode()
    if mode == "live":
        from discharge_ai.infra.llm import get_embeddings

        return list(map(float, get_embeddings().embed_query(text)))
    return _hash_vec(text, dim=dim)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)
