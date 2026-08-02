"""Toxicity filter for patient-facing summary text."""

from __future__ import annotations

import re
from dataclasses import dataclass


# Conservative clinical-safe denylist (lab / demo scope)
_TOXIC_PATTERNS = [
    r"\bkill\s+yourself\b",
    r"\b(idiot|stupid|moron)\b",
    r"\bslur\b",
    r"\bhate\s+speech\b",
    r"\bgo\s+die\b",
]


@dataclass
class ToxicityVerdict:
    filtered: bool
    text: str
    matches: list[str]
    code: str | None = None


class ToxicityFilter:
    def filter(self, text: str) -> ToxicityVerdict:
        raw = text or ""
        matches: list[str] = []
        out = raw
        for pat in _TOXIC_PATTERNS:
            for m in re.finditer(pat, out, flags=re.IGNORECASE):
                matches.append(m.group(0))
            out = re.sub(pat, "[FILTERED]", out, flags=re.IGNORECASE)
        filtered = bool(matches)
        return ToxicityVerdict(
            filtered=filtered,
            text=out,
            matches=matches,
            code="TOXICITY_FILTERED" if filtered else None,
        )


def apply_toxicity_filter(text: str) -> str:
    return ToxicityFilter().filter(text).text
