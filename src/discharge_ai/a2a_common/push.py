"""A2A Push notification client (minimal mandatory)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from discharge_ai.domain.models import PushEvent


def build_push_event(
    *,
    trace_id: str,
    patient_id: str,
    event_type: str,
    status: str,
    artifact_uri: str | None = None,
) -> PushEvent:
    """Payload shape required by FA5 / blueprint."""
    return PushEvent(
        trace_id=trace_id,
        patient_id=patient_id,
        event_type=event_type,
        status=status,
        artifact_uri=artifact_uri,
        ts=datetime.now(timezone.utc),
    )


class PushClient:
    """POST PushEvent JSON to a registered webhook URL."""

    def __init__(
        self,
        webhook_url: str,
        timeout: float = 10.0,
        client: httpx.Client | None = None,
    ):
        self.webhook_url = webhook_url
        self.timeout = timeout
        self._client = client

    def send(self, event: PushEvent) -> dict[str, Any]:
        payload = event.model_dump(mode="json")
        if self._client is not None:
            response = self._client.post(self.webhook_url, json=payload)
            response.raise_for_status()
            return response.json() if response.content else {"status_code": response.status_code}

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self.webhook_url, json=payload)
            response.raise_for_status()
            if response.content:
                try:
                    return response.json()
                except Exception:
                    return {"status_code": response.status_code}
            return {"status_code": response.status_code}

    async def asend(self, event: PushEvent) -> dict[str, Any]:
        payload = event.model_dump(mode="json")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.webhook_url, json=payload)
            response.raise_for_status()
            if response.content:
                try:
                    return response.json()
                except Exception:
                    return {"status_code": response.status_code}
            return {"status_code": response.status_code}
