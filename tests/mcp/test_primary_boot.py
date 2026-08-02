"""Phase 07 — Primary MCP bootstrap deep tests."""

from __future__ import annotations

import asyncio

import pytest
from fastmcp import Client

from services.mcp_clinical.server import MCP_PATH, create_http_app, get_mcp, ping


@pytest.mark.phase7
def test_ping_tool_direct():
    assert ping() == "pong"


@pytest.mark.phase7
def test_list_tools_via_inprocess_client():
    mcp = get_mcp()

    async def _run():
        async with Client(mcp) as client:
            tools = await client.list_tools()
            names = {t.name for t in tools}
            assert "ping" in names
            result = await client.call_tool("ping", {})
            assert result.is_error is False
            assert result.data == "pong"

    asyncio.run(_run())


@pytest.mark.phase7
def test_http_app_mounts_clinicaltools_path():
    app = create_http_app()
    paths = []
    for route in app.routes:
        path = getattr(route, "path", None)
        if path:
            paths.append(path)
    assert MCP_PATH in paths


@pytest.mark.phase7
def test_port_and_url_from_settings(project_root):
    from discharge_ai.infra.config import build_settings

    settings = build_settings(project_root=project_root)
    assert settings.ports.mcp_primary == 8200
    assert settings.urls.mcp_primary_url.endswith("/clinicaltools")


@pytest.mark.phase7
def test_live_http_server_accepts_connections(project_root):
    """Start uvicorn on an ephemeral port and prove ASGI app serves HTTP."""
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    from discharge_ai.infra.config import build_settings

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    app = create_http_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # wait for startup
    deadline = time.time() + 5
    last_err = None
    while time.time() < deadline:
        try:
            # MCP endpoint may not speak plain GET, but connection must be accepted
            with httpx.Client(timeout=1.0) as client:
                response = client.get(f"http://127.0.0.1:{port}{MCP_PATH}")
                # Any HTTP response (incl 4xx/405/406) proves the server is up
                assert response.status_code < 500
                last_err = None
                break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.1)

    server.should_exit = True
    thread.join(timeout=3)
    assert last_err is None, f"server did not become ready: {last_err}"

    settings = build_settings(project_root=project_root)
    assert settings.ports.mcp_primary == 8200
