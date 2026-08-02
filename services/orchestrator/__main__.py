"""CLI: python -m services.orchestrator [--gradio]."""

from __future__ import annotations

import argparse
import threading

import uvicorn

from discharge_ai.infra.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Host Orchestrator :8083")
    parser.add_argument(
        "--gradio",
        action="store_true",
        help="Also launch Gradio UI on port+1 (default 8084)",
    )
    parser.add_argument("--gradio-port", type=int, default=None)
    args = parser.parse_args()
    settings = get_settings()
    port = settings.ports.host_orchestrator

    if args.gradio:
        from services.orchestrator.app import build_gradio_ui

        gport = args.gradio_port or (port + 1)

        def _launch() -> None:
            demo = build_gradio_ui()
            demo.launch(
                server_name=settings.bind_host,
                server_port=gport,
                share=False,
            )

        threading.Thread(target=_launch, daemon=True).start()

    uvicorn.run(
        "services.orchestrator.app:app",
        host=settings.bind_host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
