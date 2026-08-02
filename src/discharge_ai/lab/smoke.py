"""Port / health smoke checks for the local lab mesh."""

from __future__ import annotations

import socket
import time
from dataclasses import dataclass
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from discharge_ai.lab.services import LAB_SERVICES, LabService


@dataclass(frozen=True)
class SmokeResult:
    name: str
    port: int
    ok: bool
    detail: str


LAB_CHECKS: tuple[LabService, ...] = LAB_SERVICES


def _tcp_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _http_ok(url: str, timeout: float = 2.0) -> tuple[bool, str]:
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310 — local lab only
            code = getattr(resp, "status", None) or resp.getcode()
            return True, f"HTTP {code}"
    except HTTPError as exc:
        # Any HTTP response proves the listener is up (e.g. Streamlit redirects).
        return True, f"HTTP {exc.code}"
    except URLError as exc:
        return False, str(exc.reason if hasattr(exc, "reason") else exc)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def check_one(service: LabService, *, host: str = "127.0.0.1") -> SmokeResult:
    if not _tcp_open(host, service.port):
        return SmokeResult(service.name, service.port, False, "tcp closed")
    if service.health_path is None:
        return SmokeResult(service.name, service.port, True, "tcp open")
    url = f"http://{host}:{service.port}{service.health_path}"
    ok, detail = _http_ok(url)
    return SmokeResult(service.name, service.port, ok, detail)


def check_all(
    services: Iterable[LabService] | None = None,
    *,
    host: str = "127.0.0.1",
) -> list[SmokeResult]:
    items = tuple(services) if services is not None else LAB_SERVICES
    return [check_one(s, host=host) for s in items]


def wait_until_ready(
    *,
    host: str = "127.0.0.1",
    timeout_s: float = 90.0,
    interval_s: float = 1.0,
    services: Iterable[LabService] | None = None,
) -> list[SmokeResult]:
    """Poll until every service passes or timeout."""
    items = tuple(services) if services is not None else LAB_SERVICES
    deadline = time.monotonic() + timeout_s
    last: list[SmokeResult] = []
    while time.monotonic() < deadline:
        last = check_all(items, host=host)
        if all(r.ok for r in last):
            return last
        time.sleep(interval_s)
    return last


def format_report(results: list[SmokeResult]) -> str:
    lines = []
    for r in results:
        mark = "OK " if r.ok else "FAIL"
        lines.append(f"  [{mark}] {r.name:18} :{r.port}  {r.detail}")
    failed = [r for r in results if not r.ok]
    lines.append("")
    if failed:
        lines.append(f"SMOKE FAIL — {len(failed)}/{len(results)} down")
    else:
        lines.append(f"SMOKE OK — {len(results)}/{len(results)} up")
    return "\n".join(lines)


def main() -> int:
    results = check_all()
    print(format_report(results))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
