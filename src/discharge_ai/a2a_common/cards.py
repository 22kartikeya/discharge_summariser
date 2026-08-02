"""AgentCard builder for GET /.well-known/agent.json."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AgentCapabilities(BaseModel):
    streaming: bool = False
    pushNotifications: bool = False


class AgentSkill(BaseModel):
    id: str
    name: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)


class AgentCard(BaseModel):
    name: str
    description: str
    url: str
    version: str = "0.1.0"
    protocolVersion: str = "0.2.1"
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    defaultInputModes: list[str] = Field(default_factory=lambda: ["application/json"])
    defaultOutputModes: list[str] = Field(default_factory=lambda: ["application/json"])
    skills: list[AgentSkill] = Field(default_factory=list)
    # FA5 shared-secret auth is required on A2A servers
    authentication: dict[str, Any] = Field(
        default_factory=lambda: {
            "schemes": ["header"],
            "credentials": "X-Agent-Auth-Token",
        }
    )

    def to_public_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def build_agent_card(
    *,
    name: str,
    description: str,
    url: str,
    version: str = "0.1.0",
    streaming: bool = False,
    push_notifications: bool = False,
    skills: list[AgentSkill] | None = None,
    input_modes: list[str] | None = None,
    output_modes: list[str] | None = None,
) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        url=url,
        version=version,
        capabilities=AgentCapabilities(
            streaming=streaming,
            pushNotifications=push_notifications,
        ),
        defaultInputModes=input_modes or ["application/json"],
        defaultOutputModes=output_modes or ["application/json"],
        skills=skills or [],
    )
