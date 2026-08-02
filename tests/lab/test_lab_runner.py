"""Phase 25 — local multi-process lab runner tests."""

from __future__ import annotations

import os
import socket
import stat
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from discharge_ai.infra.config import FA5_REQUIRED_PORTS
from discharge_ai.lab.services import LAB_SERVICES, fa5_ports
from discharge_ai.lab.smoke import check_all, check_one, format_report, wait_until_ready

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


@pytest.mark.phase25
def test_lab_scripts_exist_and_executable():
    for name in ("run_lab.sh", "stop_lab.sh", "smoke_ports.sh"):
        path = SCRIPTS / name
        assert path.is_file(), f"missing {path}"
        mode = path.stat().st_mode
        assert mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH), f"not executable: {path}"


@pytest.mark.phase25
def test_lab_services_cover_fa5_ports():
    by_port = {s.port for s in LAB_SERVICES}
    required = set(FA5_REQUIRED_PORTS.values())
    assert required <= by_port, f"missing ports {required - by_port}"
    # Gradio is optional (+1) — not in FA5_REQUIRED_PORTS
    names = {s.name for s in LAB_SERVICES}
    for key in (
        "mock_ehr",
        "mcp_clinical",
        "agent_extractor",
        "agent_validator",
        "agent_normalizer",
        "agent_monitor",
        "agent_summary",
        "agent_rag",
        "orchestrator",
        "hitl_dashboard",
    ):
        assert key in names
    assert "mcp_analytics" not in names


@pytest.mark.phase25
def test_run_lab_lists_all_modules():
    text = (SCRIPTS / "run_lab.sh").read_text(encoding="utf-8")
    for s in LAB_SERVICES:
        assert s.module in text, f"run_lab.sh missing module {s.module}"
    assert "no Docker" in text or "No Docker" in text or "no Docker" in text.lower()
    assert "--gradio" in text


@pytest.mark.phase25
def test_smoke_script_invokes_python_checker():
    text = (SCRIPTS / "smoke_ports.sh").read_text(encoding="utf-8")
    assert "discharge_ai.lab" in text


@pytest.mark.phase25
def test_stop_lab_covers_fa5_ports():
    text = (SCRIPTS / "stop_lab.sh").read_text(encoding="utf-8")
    for port in FA5_REQUIRED_PORTS.values():
        assert str(port) in text, f"stop_lab.sh missing port {port}"


@pytest.mark.phase25
def test_fa5_ports_helper_matches_table():
    assert fa5_ports()["mock_ehr"] == 8050
    assert fa5_ports()["hitl_dashboard"] == 8501


@pytest.mark.phase25
def test_check_one_tcp_closed():
    # Bind then close to discover a free port, then assert closed check fails
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    from discharge_ai.lab.services import LabService

    svc = LabService("ghost", "services.ghost", port, health_path=None)
    r = check_one(svc)
    assert r.ok is False
    assert "tcp" in r.detail.lower()


@pytest.mark.phase25
def test_check_one_http_health():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *_args):  # silence
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        from discharge_ai.lab.services import LabService

        svc = LabService("toy", "services.toy", port, health_path="/health")
        r = wait_until_ready(timeout_s=5.0, interval_s=0.2, services=(svc,))
        assert len(r) == 1 and r[0].ok
        report = format_report(r)
        assert "SMOKE OK" in report
    finally:
        server.shutdown()


@pytest.mark.phase25
def test_check_all_returns_ten_entries():
    # Offline: most will fail unless lab is up — still returns one row per service
    results = check_all()
    assert len(results) == len(LAB_SERVICES) == 10


@pytest.mark.phase25
@pytest.mark.skipif(
    os.environ.get("RUN_LAB_SMOKE") != "1",
    reason="Set RUN_LAB_SMOKE=1 after ./scripts/run_lab.sh for live mesh smoke",
)
def test_live_lab_smoke_green():
    results = check_all()
    assert all(r.ok for r in results), format_report(results)
