"""Shared A2A helpers: AgentCard, auth, errors, push client."""

from discharge_ai.a2a_common.auth import AUTH_HEADER, require_agent_auth, verify_agent_token
from discharge_ai.a2a_common.cards import AgentCard, AgentSkill, build_agent_card
from discharge_ai.a2a_common.errors import error_response, make_error, success_response
from discharge_ai.a2a_common.push import PushClient, build_push_event

__all__ = [
    "AUTH_HEADER",
    "AgentCard",
    "AgentSkill",
    "PushClient",
    "build_agent_card",
    "build_push_event",
    "error_response",
    "make_error",
    "require_agent_auth",
    "success_response",
    "verify_agent_token",
]
