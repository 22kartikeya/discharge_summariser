"""MCP Sampling callback — routes ModelPreferences hints to Bedrock via LangChain.

FA5 §2.3: Lang Bridge issues create_message / sample with hints;
the calling agent (client) implements this callback and returns CreateMessageResult.
"""

from __future__ import annotations

from typing import Any

import mcp.types as mcp_types
from mcp.types import CreateMessageResult, TextContent

from discharge_ai.infra.llm import (
    HINT_COMMAND_R,
    HINT_NOVA,
    LlmError,
    invoke_chat,
    resolve_model_id,
)


def _messages_to_prompt(messages: list[Any]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = getattr(msg, "role", None) or "user"
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            texts = []
            for block in content:
                if getattr(block, "type", None) == "text":
                    texts.append(getattr(block, "text", "") or "")
                elif isinstance(block, dict) and block.get("type") == "text":
                    texts.append(str(block.get("text") or ""))
                else:
                    texts.append(str(block))
            body = "\n".join(texts)
        elif hasattr(content, "text"):
            body = content.text or ""
        else:
            body = str(content or "")
        parts.append(f"{role}: {body}")
    return "\n\n".join(parts)


def _hint_from_params(params: Any) -> str:
    prefs = getattr(params, "modelPreferences", None)
    if prefs is None:
        return HINT_NOVA
    hints = getattr(prefs, "hints", None) or []
    for hint in hints:
        name = getattr(hint, "name", None) or (hint.get("name") if isinstance(hint, dict) else None)
        if name:
            return str(name)
    return HINT_NOVA


def bedrock_sampling_handler(messages, params, context) -> CreateMessageResult:  # noqa: ANN001
    """FastMCP SamplingHandler → Bedrock ChatBedrockConverse."""
    prompt = _messages_to_prompt(list(messages or []))
    system = getattr(params, "systemPrompt", None)
    if system:
        prompt = f"system: {system}\n\n{prompt}"

    hint = _hint_from_params(params)
    model_id = resolve_model_id(hint)
    try:
        result = invoke_chat(prompt, model_hint=hint)
        text = result["text"]
        used = result["model_used"]
    except LlmError as exc:
        # Surface as ErrorData-compatible raise; create_sampling_callback catches Exception
        raise RuntimeError(f"{exc.code}: {exc}") from exc

    return CreateMessageResult(
        role="assistant",
        model=used,
        content=TextContent(type="text", text=text),
        stopReason="endTurn",
    )


def model_preferences_for_hint(hint: str) -> list[str]:
    """Short FA5 hint names passed to ctx.sample(model_preferences=...)."""
    name = (hint or HINT_NOVA).strip().lower()
    if name in {HINT_COMMAND_R, "command-r", "en"}:
        return [HINT_COMMAND_R]
    return [HINT_NOVA]
