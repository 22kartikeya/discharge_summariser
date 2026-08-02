"""Hallucination / faithfulness checker — block below 0.7."""

from __future__ import annotations

import re
from dataclasses import dataclass

FAITHFULNESS_MIN = 0.7

_FILLER = {
    "based",
    "on",
    "the",
    "patient",
    "records",
    "record",
    "a",
    "an",
    "of",
    "to",
    "and",
    "is",
    "are",
    "from",
    "i",
    "don",
    "t",
    "know",
    "this",
    "information",
    "not",
    "available",
    "in",
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


@dataclass
class HallucinationVerdict:
    blocked: bool
    faithfulness: float
    code: str | None = None


class HallucinationChecker:
    """Faithfulness ≈ share of answer content tokens supported by context."""

    def __init__(self, *, min_score: float = FAITHFULNESS_MIN):
        self.min_score = min_score

    def score(self, answer: str, context: str) -> float:
        ans = _tokens(answer) - _FILLER
        ctx = _tokens(context)
        if not ans:
            return 1.0
        return len(ans & ctx) / len(ans)

    def check(
        self,
        answer: str,
        context: str,
        *,
        faithfulness_override: float | None = None,
    ) -> HallucinationVerdict:
        faithfulness = (
            float(faithfulness_override)
            if faithfulness_override is not None
            else self.score(answer, context)
        )
        blocked = faithfulness < self.min_score
        return HallucinationVerdict(
            blocked=blocked,
            faithfulness=round(faithfulness, 3),
            code="HALLUCINATION_BLOCKED" if blocked else None,
        )
