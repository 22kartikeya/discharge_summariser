"""Safe pipeline logger — always PII-redacts before write."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from discharge_ai.guardrails.pii import PIIRedactor
from discharge_ai.infra.config import get_settings


class PipelineLogger:
    """Append-only `data/reports/logs/pipeline.log` with redaction."""

    def __init__(self, path: Path | None = None):
        settings = get_settings()
        log_dir = settings.abs_path(settings.paths.data_reports) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = path or (log_dir / "pipeline.log")
        self._redactor = PIIRedactor()

    def write(self, message: str, *, trace_id: str | None = None) -> str:
        safe = self._redactor.redact_text(message)
        ts = datetime.now(timezone.utc).isoformat()
        line = f"{ts} trace={trace_id or '-'} {safe}\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
        return safe
