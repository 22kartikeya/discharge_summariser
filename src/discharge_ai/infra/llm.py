"""Bedrock LLM + embeddings helpers (FA5 live stack).

Primary: amazon.nova-lite-v1:0 (multilingual / non-English hints)
Fallback: cohere.command-r-plus-v1:0 (English hints)
Embeddings: cohere.embed-english-v3 (via Bedrock)

Credentials come only from environment / .env — never hardcode in source.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv

from discharge_ai.infra.config import get_settings

load_dotenv()  # ensure AWS_* from .env are visible to os.getenv / boto3

# FA5 ModelPreferences hint names → Bedrock model IDs (overridable via env)
HINT_NOVA = "nova-lite"
HINT_COMMAND_R = "command-r-plus"

DEFAULT_PRIMARY_ID = "amazon.nova-lite-v1:0"
DEFAULT_FALLBACK_ID = "cohere.command-r-plus-v1:0"
DEFAULT_EMBEDDING_ID = "cohere.embed-english-v3"


class LlmError(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def bedrock_credentials() -> dict[str, str]:
    access = _env("AWS_ACCESS_KEY_ID")
    secret = _env("AWS_SECRET_ACCESS_KEY")
    region = _env("AWS_REGION_NAME", "us-east-1") or "us-east-1"
    if not access or not secret:
        raise LlmError(
            "LLM_CONFIG",
            "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are required when LLM_MODE=live",
        )
    return {
        "aws_access_key_id": access,
        "aws_secret_access_key": secret,
        "region_name": region,
    }


def primary_model_id() -> str:
    return _env("BEDROCK_PRIMARY_MODEL_ID", DEFAULT_PRIMARY_ID) or DEFAULT_PRIMARY_ID


def fallback_model_id() -> str:
    return _env("BEDROCK_FALLBACK_MODEL_ID", DEFAULT_FALLBACK_ID) or DEFAULT_FALLBACK_ID


def embedding_model_id() -> str:
    return (
        _env("BEDROCK_EMBEDDING_MODEL_ID", DEFAULT_EMBEDDING_ID) or DEFAULT_EMBEDDING_ID
    )


def max_tokens() -> int:
    raw = _env("BEDROCK_MAX_TOKENS", "500") or "500"
    try:
        return int(raw)
    except ValueError:
        return 500


def resolve_model_id(hint: str | None = None) -> str:
    """Map FA5 sampling hints to Bedrock model IDs."""
    settings = get_settings()
    name = (hint or settings.llm.primary_model or HINT_NOVA).strip().lower()

    # Accept either short hints or full Bedrock IDs
    if name.startswith("amazon.") or name.startswith("cohere.") or name.startswith(
        "anthropic."
    ):
        return name
    if name in {HINT_NOVA, "nova", "amazon.nova-lite-v1:0"}:
        return primary_model_id()
    if name in {HINT_COMMAND_R, "command-r", "command_r_plus"}:
        return fallback_model_id()
    # Unknown hint → primary
    return primary_model_id()


def hint_for_language(source_language: str | None) -> str:
    """FA5: nova-lite for non-English; command-r-plus for English."""
    lang = (source_language or "").strip().lower()
    if lang in {"", "en", "eng", "english"}:
        return HINT_COMMAND_R
    return HINT_NOVA


@lru_cache(maxsize=4)
def get_chat_model(model_id: str):
    """Build ChatBedrockConverse for a Bedrock model id."""
    from langchain_aws import ChatBedrockConverse

    creds = bedrock_credentials()
    return ChatBedrockConverse(
        model_id=model_id,
        region_name=creds["region_name"],
        aws_access_key_id=creds["aws_access_key_id"],
        aws_secret_access_key=creds["aws_secret_access_key"],
        max_tokens=max_tokens(),
    )


def get_embeddings():
    """Bedrock Cohere embeddings (for later RAG phases)."""
    from langchain_aws import BedrockEmbeddings

    creds = bedrock_credentials()
    return BedrockEmbeddings(
        model_id=embedding_model_id(),
        region_name=creds["region_name"],
        aws_access_key_id=creds["aws_access_key_id"],
        aws_secret_access_key=creds["aws_secret_access_key"],
    )


def invoke_chat(prompt: str, *, model_hint: str | None = None) -> dict[str, Any]:
    """Synchronous Bedrock chat. Returns text + model_used."""
    model_id = resolve_model_id(model_hint)
    try:
        llm = get_chat_model(model_id)
        message = llm.invoke(prompt)
        content = message.content
        if isinstance(content, list):
            # Converse may return content blocks
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("text"):
                    parts.append(block["text"])
                elif hasattr(block, "get"):
                    parts.append(str(block.get("text") or block))
                else:
                    parts.append(str(block))
            text = "\n".join(parts)
        else:
            text = str(content)
        return {"text": text, "model_used": model_id}
    except LlmError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise LlmError("LLM_INVOKE_FAILED", f"{model_id}: {exc}") from exc


def clear_llm_cache() -> None:
    get_chat_model.cache_clear()


_CONF_RE = re.compile(
    r"CONFIDENCE\s*[:=]\s*([01](?:\.\d+)?)", re.IGNORECASE
)
_TEXT_RE = re.compile(
    r"(?:TRANSLATION|RESULT|OUTPUT)\s*[:=]\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)


def parse_lang_bridge_response(raw: str) -> tuple[str, float]:
    """Parse TRANSLATION/RESULT + CONFIDENCE lines; fall back to full text."""
    text = (raw or "").strip()
    confidence = 0.85
    conf_match = _CONF_RE.search(text)
    if conf_match:
        try:
            confidence = float(conf_match.group(1))
            confidence = max(0.0, min(1.0, confidence))
        except ValueError:
            confidence = 0.85
        # Strip confidence line from body
        text = _CONF_RE.sub("", text).strip()

    body_match = _TEXT_RE.search(text)
    if body_match:
        text = body_match.group(1).strip()

    # Clean leftover labels
    text = re.sub(r"^TRANSLATION\s*[:=]\s*", "", text, flags=re.IGNORECASE).strip()
    return text, confidence
