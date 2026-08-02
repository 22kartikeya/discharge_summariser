"""Medical Lang Bridge — translate / expand abbreviations via MCP Sampling.

FA5 rule: the tool does NOT call Bedrock directly. It issues ctx.sample()
with ModelPreferences hints; the client sampling_callback runs the LLM.
"""

from __future__ import annotations

from typing import Any

from discharge_ai.infra.llm import hint_for_language, parse_lang_bridge_response
from discharge_ai.infra.sampling import model_preferences_for_hint

VALID_TASKS = {"translate", "abbreviate"}


def _error(code: str, message: str) -> dict[str, Any]:
    return {
        "error": {"code": code, "message": message},
        "text": None,
        "confidence": None,
        "model_used": None,
    }


def build_lang_bridge_prompt(
    *,
    text: str,
    task: str,
    source_language: str | None,
) -> tuple[str, str]:
    """Return (system_prompt, user_message)."""
    lang = source_language or "auto"
    if task == "abbreviate":
        system = (
            "You are a clinical language normalizer. Expand medical abbreviations "
            "and clarify clinical wording into clear English. "
            "Respond in this exact format:\n"
            "RESULT: <normalized English text>\n"
            "CONFIDENCE: <0.0-1.0>"
        )
        user = f"Source language hint: {lang}\n\nText:\n{text}"
    else:
        system = (
            "You are a medical translation assistant. Translate the clinical text "
            "into clear English, preserving clinical meaning (drug names, dosages, "
            "diagnoses). Respond in this exact format:\n"
            "TRANSLATION: <English text>\n"
            "CONFIDENCE: <0.0-1.0>"
        )
        user = f"Source language: {lang}\n\nText to translate:\n{text}"
    return system, user


async def run_lang_bridge(
    *,
    text: str,
    task: str = "translate",
    source_language: str | None = None,
    sample_fn,
) -> dict[str, Any]:
    """Core Lang Bridge logic.

    `sample_fn` is typically `ctx.sample` — injected so unit tests can stub it.
    """
    if not text or not str(text).strip():
        return _error("LANG_BRIDGE_FAILED", "text is required")

    task_norm = (task or "translate").strip().lower()
    if task_norm not in VALID_TASKS:
        return _error(
            "UNSUPPORTED_FORMAT",
            f"task must be one of {sorted(VALID_TASKS)}; got '{task}'",
        )

    hint = hint_for_language(source_language)
    # English abbreviation work also prefers command-r-plus
    if task_norm == "abbreviate" and hint_for_language(source_language) == "command-r-plus":
        hint = "command-r-plus"

    system, user = build_lang_bridge_prompt(
        text=text.strip(),
        task=task_norm,
        source_language=source_language,
    )

    try:
        result = await sample_fn(
            user,
            system_prompt=system,
            model_preferences=model_preferences_for_hint(hint),
            max_tokens=500,
            temperature=0.2,
        )
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        code = "LLM_TIMEOUT" if "timeout" in msg.lower() else "LANG_BRIDGE_FAILED"
        return _error(code, msg)

    raw = getattr(result, "text", None) or str(getattr(result, "result", "") or "")
    if not raw or not str(raw).strip():
        return _error("LANG_BRIDGE_FAILED", "Empty sampling response")

    cleaned, confidence = parse_lang_bridge_response(str(raw))
    # Prefer model id from sampling history if available
    model_used = hint
    history = getattr(result, "history", None) or []
    # FastMCP SamplingResult may not expose model; client CreateMessageResult does
    # We also accept model from result.response if sample_step style
    response = getattr(result, "response", None)
    if response is not None:
        model_used = getattr(response, "model", None) or model_used

    return {
        "text": cleaned,
        "confidence": confidence,
        "model_used": model_used,
        "hint": hint,
        "task": task_norm,
    }
