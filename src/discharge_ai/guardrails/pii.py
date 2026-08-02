"""PII redaction for logs and sinks — never emit raw PHI."""

from __future__ import annotations

import re
from dataclasses import dataclass


# Indian + general patterns (FA5: name, phone, Aadhaar, PAN)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[-.\s]*)?(?:\(?\d{2,5}\)?[-.\s]*)?\d{3,5}[-.\s]?\d{4,5}(?!\d)"
)
_AADHAAR_RE = re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
# Simple "Name: First Last" / labeled name fields
_NAME_LABEL_RE = re.compile(
    r"\b((?:patient[_\s-]?name|full[_\s-]?name|name)\s*[:=]\s*)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",
    re.IGNORECASE,
)
# Email as bonus PHI
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


@dataclass
class RedactionResult:
    text: str
    redacted_counts: dict[str, int]


class PIIRedactor:
    """Mask phone, Aadhaar, PAN, labeled names, emails."""

    def redact(self, text: str) -> RedactionResult:
        if text is None:
            return RedactionResult(text="", redacted_counts={})
        counts = {"phone": 0, "aadhaar": 0, "pan": 0, "name": 0, "email": 0}
        out = str(text)

        def _sub(pattern: re.Pattern[str], repl: str, key: str, s: str) -> str:
            def replacer(m: re.Match[str]) -> str:
                counts[key] += 1
                if key == "name" and m.lastindex and m.lastindex >= 2:
                    return f"{m.group(1)}[REDACTED_NAME]"
                return repl

            return pattern.sub(replacer, s)

        out = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", "email", out)
        out = _sub(_AADHAAR_RE, "[REDACTED_AADHAAR]", "aadhaar", out)
        out = _sub(_PAN_RE, "[REDACTED_PAN]", "pan", out)
        out = _sub(_PHONE_RE, "[REDACTED_PHONE]", "phone", out)
        out = _sub(_NAME_LABEL_RE, "[REDACTED_NAME]", "name", out)
        return RedactionResult(text=out, redacted_counts=counts)

    def redact_text(self, text: str) -> str:
        return self.redact(text).text


def redact_pii(text: str) -> str:
    return PIIRedactor().redact_text(text)
