"""Canonical lab service table for run_lab / smoke / tests."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LabService:
    """One local process in the FA5 mesh."""

    name: str
    module: str  # python -m <module>
    port: int
    extra_args: tuple[str, ...] = ()
    # health path for HTTP GET; None → TCP connect only (MCP mounts)
    health_path: str | None = "/health"


# Start order: infra → agents → host → HITL
LAB_SERVICES: tuple[LabService, ...] = (
    LabService("mock_ehr", "services.mock_ehr", 8050, health_path="/health"),
    LabService("mcp_clinical", "services.mcp_clinical", 8200, health_path=None),
    # mcp_analytics (8201) intentionally omitted — risk scoring is in-process
    LabService("agent_extractor", "services.agent_extractor", 8100),
    LabService("agent_validator", "services.agent_validator", 8101),
    LabService("agent_normalizer", "services.agent_normalizer", 8102),
    LabService("agent_monitor", "services.agent_monitor", 8103),
    LabService("agent_summary", "services.agent_summary", 8104),
    LabService("agent_rag", "services.agent_rag", 8105),
    LabService(
        "orchestrator",
        "services.orchestrator",
        8083,
        extra_args=("--gradio",),
        health_path="/health",
    ),
    LabService(
        "hitl_dashboard",
        "services.hitl_dashboard",
        8501,
        health_path="/",
    ),
)


def service_by_name(name: str) -> LabService:
    for s in LAB_SERVICES:
        if s.name == name:
            return s
    raise KeyError(name)


def fa5_ports() -> dict[str, int]:
    return {s.name: s.port for s in LAB_SERVICES}
