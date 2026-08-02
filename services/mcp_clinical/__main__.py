"""CLI: python -m services.mcp_clinical"""

from __future__ import annotations

import uvicorn

from discharge_ai.infra.config import get_settings
from services.mcp_clinical.server import MCP_PATH, create_http_app


def main() -> None:
    settings = get_settings()
    app = create_http_app(MCP_PATH)
    uvicorn.run(
        app,
        host=settings.bind_host,
        port=settings.ports.mcp_primary,
        log_level="info",
    )


if __name__ == "__main__":
    main()
