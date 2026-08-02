"""CLI: python -m services.mock_ehr"""

from __future__ import annotations

import uvicorn

from discharge_ai.infra.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "services.mock_ehr.app:app",
        host=settings.bind_host,
        port=settings.ports.mock_ehr,
        reload=False,
    )


if __name__ == "__main__":
    main()
