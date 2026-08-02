"""LangFuse tracer wrapper — env-only keys; no-op when disabled/unset."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from discharge_ai.guardrails.pii import PIIRedactor
from discharge_ai.infra.config import get_settings


@dataclass
class SpanRecord:
    name: str
    trace_id: str
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    output: Any = None


@dataclass
class TraceBuffer:
    """In-memory spans for tests when LangFuse SDK is unavailable."""

    spans: list[SpanRecord] = field(default_factory=list)


_BUFFER = TraceBuffer()


def get_trace_buffer() -> TraceBuffer:
    return _BUFFER


def clear_trace_buffer() -> None:
    _BUFFER.spans.clear()


class LangfuseTracer:
    """Lightweight tracer.

    - If LANGFUSE_ENABLED + keys → best-effort real Langfuse client (v3 SDK)
    - Always records redacted spans into an in-process buffer for tests
    """

    def __init__(self) -> None:
        self._redactor = PIIRedactor()
        self._client = None
        settings = get_settings()
        lf = settings.langfuse
        if lf.enabled and lf.public_key and lf.secret_key:
            try:
                from langfuse import Langfuse  # type: ignore

                kwargs: dict[str, Any] = {
                    "public_key": lf.public_key,
                    "secret_key": lf.secret_key,
                }
                if lf.host:
                    kwargs["host"] = lf.host
                self._client = Langfuse(**kwargs)
            except Exception:
                self._client = None

    def auth_check(self) -> bool:
        """Return True if the live Langfuse client authenticates."""
        if self._client is None:
            return False
        try:
            return bool(self._client.auth_check())
        except Exception:
            return False

    def flush(self) -> None:
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:
                pass

    @contextmanager
    def span(
        self,
        name: str,
        *,
        trace_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[SpanRecord]:
        meta = dict(metadata or {})
        # Redact string metadata values
        for k, v in list(meta.items()):
            if isinstance(v, str):
                meta[k] = self._redactor.redact_text(v)
        record = SpanRecord(name=name, trace_id=trace_id, metadata=meta)
        remote = None
        try:
            if self._client is not None:
                try:
                    # Langfuse SDK v3: start_span + update/end (+ flush by caller)
                    remote = self._client.start_span(
                        name=name,
                        metadata={**meta, "pipeline_trace_id": trace_id},
                    )
                except Exception:
                    remote = None
            yield record
        except Exception as exc:  # noqa: BLE001
            record.status = "error"
            record.output = self._redactor.redact_text(str(exc))
            raise
        finally:
            if isinstance(record.output, str):
                record.output = self._redactor.redact_text(record.output)
            _BUFFER.spans.append(record)
            if remote is not None:
                try:
                    remote.update(
                        metadata={**meta, "pipeline_trace_id": trace_id, "status": record.status},
                        output=record.output,
                    )
                    remote.end()
                except Exception:
                    pass


def get_tracer() -> LangfuseTracer:
    return LangfuseTracer()


def span_names_for_pipeline(trace_id: str) -> list[str]:
    return [s.name for s in _BUFFER.spans if s.trace_id == trace_id]
