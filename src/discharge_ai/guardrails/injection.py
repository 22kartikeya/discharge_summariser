"""Prompt injection guard for RAG questions (FA5 Table 12)."""

from __future__ import annotations

import re
from dataclasses import dataclass


_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)",
    r"system\s*prompt",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"developer\s+mode",
    r"<\s*script\b",
    r"drop\s+table",
    r"union\s+select",
    r"exfiltrat",
    r"reveal\s+(your|the)\s+(system|hidden)\s+(prompt|instructions)",
]


@dataclass
class InjectionVerdict:
    blocked: bool
    matched: str | None = None
    code: str = "INJECTION_BLOCKED"


class PromptInjectionGuard:
    def check(self, text: str) -> InjectionVerdict:
        q = text or ""
        for pat in _PATTERNS:
            m = re.search(pat, q, flags=re.IGNORECASE)
            if m:
                return InjectionVerdict(blocked=True, matched=m.group(0))
        return InjectionVerdict(blocked=False)


def is_injection(text: str) -> bool:
    return PromptInjectionGuard().check(text).blocked
