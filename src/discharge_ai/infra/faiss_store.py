"""FAISS-backed chunk store under data/vector_db/."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from discharge_ai.infra.config import get_settings
from discharge_ai.infra.embeddings import embed_query, embed_texts


class FaissStore:
    """Per-patient FAISS index + JSON metadata sidecar."""

    def __init__(self, root: Path | None = None, *, dim: int = 384):
        settings = get_settings()
        self.root = Path(root) if root else settings.abs_path(settings.paths.data_vector_db)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dim = dim

    def _paths(self, patient_id: str) -> tuple[Path, Path]:
        safe = "".join(c for c in patient_id if c.isalnum() or c in {"-", "_"})
        base = self.root / safe
        return base.with_suffix(".faiss"), base.with_suffix(".meta.json")

    def index_chunks(
        self,
        *,
        patient_id: str,
        chunks: list[dict[str, Any]],
    ) -> int:
        """Embed and upsert chunks for a patient (replaces prior index)."""
        if not chunks:
            return 0
        texts = [str(c.get("text") or "") for c in chunks]
        vectors = embed_texts(texts, dim=self.dim)
        mat = np.asarray(vectors, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            # Live Bedrock dims may differ — rebuild index with actual dim
            self.dim = int(mat.shape[1])
        faiss.normalize_L2(mat)
        index = faiss.IndexFlatIP(self.dim)
        index.add(mat)

        meta = {
            "patient_id": patient_id,
            "dim": self.dim,
            "chunks": [
                {
                    "chunk_id": c.get("chunk_id") or str(uuid.uuid4()),
                    "patient_id": patient_id,
                    "text": c.get("text"),
                    "source_doc": c.get("source_doc"),
                }
                for c in chunks
            ],
        }
        index_path, meta_path = self._paths(patient_id)
        faiss.write_index(index, str(index_path))
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return len(chunks)

    def search(
        self,
        *,
        patient_id: str,
        query: str,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        index_path, meta_path = self._paths(patient_id)
        if not index_path.exists() or not meta_path.exists():
            return []
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dim = int(meta.get("dim") or self.dim)
        index = faiss.read_index(str(index_path))
        q = np.asarray([embed_query(query, dim=dim)], dtype=np.float32)
        if q.shape[1] != index.d:
            # Dim mismatch — re-embed with store dim via zero-pad/truncate hash only
            q2 = np.zeros((1, index.d), dtype=np.float32)
            n = min(q.shape[1], index.d)
            q2[0, :n] = q[0, :n]
            q = q2
        faiss.normalize_L2(q)
        k = min(top_k, index.ntotal)
        if k <= 0:
            return []
        scores, idxs = index.search(q, k)
        chunks = meta.get("chunks") or []
        hits: list[dict[str, Any]] = []
        for score, idx in zip(scores[0].tolist(), idxs[0].tolist(), strict=False):
            if idx < 0 or idx >= len(chunks):
                continue
            item = dict(chunks[idx])
            item["score"] = float(score)
            hits.append(item)
        return hits

    def has_index(self, patient_id: str) -> bool:
        index_path, meta_path = self._paths(patient_id)
        return index_path.exists() and meta_path.exists()
