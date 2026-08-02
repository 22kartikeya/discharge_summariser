#!/usr/bin/env bash
# Start every Discharge AI lab service (no Docker).
#
# Usage:
#   ./scripts/start_all.sh
#   ./scripts/start_all.sh --no-gradio
#   ./scripts/start_all.sh --no-wait
#
# Stop with:
#   ./scripts/stop_lab.sh
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Discharge AI — starting all services"
echo "    project: $ROOT"

# Prefer uv for a reproducible .venv; fall back to existing venv / setup_local
if [[ ! -d .venv ]]; then
  if command -v uv >/dev/null 2>&1; then
    echo "==> Creating .venv with uv sync"
    uv sync
  elif [[ -x "$ROOT/scripts/setup_local.sh" ]]; then
    echo "==> No .venv — running setup_local.sh"
    "$ROOT/scripts/setup_local.sh"
  else
    echo "ERROR: .venv missing. Install deps with: uv sync   (or ./scripts/setup_local.sh)"
    exit 1
  fi
fi

if [[ ! -f .env ]]; then
  if [[ -f .env.example ]]; then
    echo "==> Creating .env from .env.example"
    cp .env.example .env
    echo "    Edit .env and set AGENT_AUTH_TOKEN (and AWS_* if LLM_MODE=live)"
  else
    echo "ERROR: .env missing"
    exit 1
  fi
fi

# shellcheck disable=SC1091
set -a
source .env
set +a

if [[ -z "${AGENT_AUTH_TOKEN:-}" ]]; then
  echo "ERROR: AGENT_AUTH_TOKEN not set in .env"
  exit 1
fi

exec "$ROOT/scripts/run_lab.sh" "$@"
