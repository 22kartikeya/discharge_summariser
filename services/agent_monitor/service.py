"""Discharge Monitor discovery — MCP Watcher via Roots only (never open paths)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastmcp import Client

from discharge_ai.infra.config import get_settings
from services.mcp_clinical.server import get_mcp


async def discover_documents_async(
    *,
    patient_id: str | None = None,
    since_ts: str | None = None,
) -> dict[str, Any]:
    """Call Primary MCP `clinical_watcher` with client Roots declared.

    FA5: agent must not list filesystem paths directly — only patient_id (+ optional since_ts).
    """
    settings = get_settings()
    mcp = get_mcp()
    root_uri = settings.roots_uri
    args: dict[str, Any] = {}
    if patient_id:
        args["patient_id"] = patient_id

    async with Client(mcp, roots=[root_uri]) as client:
        result = await client.call_tool("clinical_watcher", args)
        if result.is_error:
            return {
                "error": {
                    "code": "WATCHER_FAILED",
                    "message": str(getattr(result, "content", result)),
                },
                "patient_ids": [],
                "files": [],
                "root_uri": root_uri,
            }
        data = result.data if isinstance(result.data, dict) else {}
        if data.get("error"):
            return data

        files = list(data.get("files") or [])
        if since_ts:
            # Soft filter: keep files whose path/name sorts after since_ts marker if present;
            # seed files lack reliable mtime in DocumentRef — attach note, leave list intact
            # unless DocumentRef gains mtime later.
            data = {
                **data,
                "since_ts": since_ts,
                "since_ts_note": "since_ts accepted; DocumentRef has no mtime yet — full list returned",
            }
        return {
            "patient_ids": data.get("patient_ids") or [],
            "files": files,
            "root_uri": data.get("root_uri") or root_uri,
            "mcp_primary_url": settings.urls.mcp_primary_url,
            "since_ts": since_ts,
        }


def discover_documents(
    *,
    patient_id: str | None = None,
    since_ts: str | None = None,
) -> dict[str, Any]:
    """Sync wrapper for FastAPI handlers."""
    return asyncio.run(
        discover_documents_async(patient_id=patient_id, since_ts=since_ts)
    )
