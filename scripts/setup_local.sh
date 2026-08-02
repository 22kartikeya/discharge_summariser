#!/usr/bin/env bash
# Local lab setup for FA5 Discharge AI — no Docker.
# Idempotent: safe to re-run before a full test pass.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Project root: $ROOT"

if [[ ! -d .venv ]]; then
  echo "==> Creating .venv (Python 3.11+)"
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# Prefer existing install; only reinstall if import fails
if ! python -c "import discharge_ai" >/dev/null 2>&1; then
  python -m pip install -q --upgrade pip
  echo "==> Installing package + dev deps"
  pip install -q -e ".[dev]"
else
  echo "==> Package already installed (discharge-ai)"
fi
if [[ ! -f .env ]]; then
  echo "==> Creating .env from .env.example"
  cp .env.example .env
  echo "    Edit .env: set AGENT_AUTH_TOKEN, and AWS_* if LLM_MODE=live"
else
  echo "==> .env already present"
fi

# shellcheck disable=SC1091
set -a
source .env
set +a

echo "==> Seeding data/input + rules"
python scripts/seed_input.py

echo "==> Exporting Mock EHR JSON store"
python scripts/export_ehr_json.py

echo "==> Smoke: imports + settings"
python - <<'PY'
from discharge_ai.infra.config import get_settings, clear_settings_cache
clear_settings_cache()
s = get_settings()
assert s.auth.token, "AGENT_AUTH_TOKEN / auth.token missing"
assert s.ports.agent_validator == 8101
print(f"  LLM_MODE={s.llm.mode}")
print(f"  AGENT_AUTH_TOKEN set ({len(s.auth.token)} chars)")
print(f"  EHR={s.urls.ehr_base_url}")
print(f"  MCP primary={s.urls.mcp_primary_url}")
print(f"  roots={s.abs_path(s.paths.data_input)}")
PY

if [[ "${LLM_MODE:-live}" == "live" ]]; then
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" || -z "${AWS_SECRET_ACCESS_KEY:-}" ]]; then
    echo "ERROR: LLM_MODE=live but AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY not set in .env"
    exit 1
  fi
  echo "==> Smoke: Bedrock (Nova Lite)"
  python - <<'PY'
from discharge_ai.infra.llm import invoke_chat, primary_model_id
out = invoke_chat("Reply with exactly: PONG", model_hint="nova-lite")
print(f"  model={out.get('model_used') or primary_model_id()}")
print(f"  reply={out.get('text')!r}"[:200])
assert out.get("text") and str(out["text"]).strip(), "empty Bedrock reply"
print("  Bedrock OK")
PY
else
  echo "==> Skipping Bedrock smoke (LLM_MODE!=live)"
fi

echo
echo "Setup complete. Start the full local mesh with:"
echo "  ./scripts/run_lab.sh"
echo "  ./scripts/smoke_ports.sh"
echo "  # Host http://127.0.0.1:8083  Gradio :8084  HITL :8501"
echo "  ./scripts/stop_lab.sh"
echo
echo "Run tests with:"
echo "  source .venv/bin/activate"
echo "  pytest -q                 # full suite (incl. live if AWS works)"
echo "  pytest -m 'not live' -q   # offline-only"
echo "  pytest -m live -v         # Bedrock / Sampling only"
echo "  pytest -m phase25 -v      # lab runner tests"
echo
echo "Optional single-service terminals:"
echo "  python -m services.mock_ehr"
echo "  python -m services.mcp_clinical"
echo "  python -m services.agent_monitor"
echo "  python -m services.agent_extractor"
echo "  python -m services.agent_normalizer"
echo "  python -m services.agent_validator"
echo "  python -m services.agent_summary"
echo "  python -m services.agent_rag"
echo "  python -m services.orchestrator --gradio"
echo "  python -m services.hitl_dashboard"
echo
echo "A2A calls need header: X-Agent-Auth-Token: \$AGENT_AUTH_TOKEN"
