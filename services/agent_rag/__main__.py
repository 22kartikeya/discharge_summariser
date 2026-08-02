"""CLI: python -m services.agent_rag"""

from __future__ import annotations

import uvicorn

from discharge_ai.infra.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "services.agent_rag.app:app",
        host=settings.bind_host,
        port=settings.ports.agent_rag,
        log_level="info",
        timeout_keep_alive=120,
    )


if __name__ == "__main__":
    main()
