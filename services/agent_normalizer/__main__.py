"""CLI: python -m services.agent_normalizer"""

from __future__ import annotations

import uvicorn

from discharge_ai.infra.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "services.agent_normalizer.app:app",
        host=settings.bind_host,
        port=settings.ports.agent_normalizer,
        log_level="info",
    )


if __name__ == "__main__":
    main()
