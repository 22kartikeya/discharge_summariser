"""Tiny FastAPI app used only in tests to prove auth + AgentCard wiring."""

from __future__ import annotations

from fastapi import Depends, FastAPI

from discharge_ai.a2a_common.auth import require_agent_auth
from discharge_ai.a2a_common.cards import AgentSkill, build_agent_card
from discharge_ai.a2a_common.errors import success_response


def create_ping_app(
    *,
    name: str = "ping-agent",
    url: str = "http://127.0.0.1:59999",
    streaming: bool = False,
    push_notifications: bool = True,
) -> FastAPI:
    app = FastAPI(title=name)
    card = build_agent_card(
        name=name,
        description="Ephemeral ping agent for A2A common-kit tests",
        url=url,
        streaming=streaming,
        push_notifications=push_notifications,
        skills=[AgentSkill(id="ping", name="Ping", description="Health ping")],
    )

    @app.get("/.well-known/agent.json")
    def agent_card():
        return card.to_public_dict()

    @app.post("/ping")
    def ping(_token: str = Depends(require_agent_auth)):
        return success_response({"pong": True}, status="ok")

    return app
