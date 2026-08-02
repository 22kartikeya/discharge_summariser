#!/usr/bin/env bash
# Smoke-check every FA5 lab port (no Docker).
# Usage: ./scripts/smoke_ports.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

if [[ -f .env ]]; then
  # shellcheck disable=SC1091
  set -a
  source .env
  set +a
fi

echo "Smoke ports (FA5 local mesh)"
python -m discharge_ai.lab
