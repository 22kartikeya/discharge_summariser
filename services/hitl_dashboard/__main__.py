"""CLI: python -m services.hitl_dashboard  → streamlit on :8501"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from discharge_ai.infra.config import get_settings


def main() -> None:
    settings = get_settings()
    app = Path(__file__).resolve().parent / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.address",
        settings.bind_host,
        "--server.port",
        str(settings.ports.hitl_dashboard),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
