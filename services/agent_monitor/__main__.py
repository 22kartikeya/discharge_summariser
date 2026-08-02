"""CLI: python -m services.agent_monitor"""

from __future__ import annotations

import uvicorn

from discharge_ai.infra.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "services.agent_monitor.app:app",
        host=settings.bind_host,
        port=settings.ports.agent_monitor,
        log_level="info",
    )


if __name__ == "__main__":
    main()
