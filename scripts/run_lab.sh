#!/usr/bin/env bash
# Start the full FA5 local mesh (no Docker).
# Usage: ./scripts/run_lab.sh [--no-wait] [--no-gradio]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NO_WAIT=0
GRADIO=1
for arg in "$@"; do
  case "$arg" in
    --no-wait) NO_WAIT=1 ;;
    --no-gradio) GRADIO=0 ;;
    -h|--help)
      echo "Usage: $0 [--no-wait] [--no-gradio]"
      exit 0
      ;;
  esac
done

if [[ ! -d .venv ]]; then
  echo "ERROR: .venv missing — run ./scripts/setup_local.sh first"
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [[ -f .env ]]; then
  # shellcheck disable=SC1091
  set -a
  source .env
  set +a
fi

export PROJECT_ROOT="${PROJECT_ROOT:-$ROOT}"
if [[ -z "${AGENT_AUTH_TOKEN:-}" ]]; then
  echo "ERROR: AGENT_AUTH_TOKEN not set (put it in .env)"
  exit 1
fi

LOG_DIR="$ROOT/data/reports/logs"
PID_FILE="$LOG_DIR/lab.pids"
mkdir -p "$LOG_DIR"

# Prefer clean restart
if [[ -x "$ROOT/scripts/stop_lab.sh" ]]; then
  "$ROOT/scripts/stop_lab.sh" >/dev/null 2>&1 || true
fi
: > "$PID_FILE"

start_one() {
  local name="$1"
  shift
  local logfile="$LOG_DIR/${name}.log"
  echo "==> starting $name → $logfile"
  # Detach from this shell's process group so services survive run_lab exit
  local pid
  pid="$(
    LOGFILE="$logfile" ROOT="$ROOT" python - "$@" <<'PY'
import os, subprocess, sys
logfile = os.environ["LOGFILE"]
root = os.environ["ROOT"]
cmd = sys.argv[1:]
log = open(logfile, "ab", buffering=0)
proc = subprocess.Popen(
    cmd,
    cwd=root,
    stdout=log,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
    env=os.environ.copy(),
)
print(proc.pid)
PY
  )"
  echo "${name}:${pid}" >> "$PID_FILE"
  echo "    pid=$pid"
}

echo "Project root: $ROOT"
echo "Logs:         $LOG_DIR"
echo "Auth token:   set (${#AGENT_AUTH_TOKEN} chars)"
echo

# Infra first (mcp_analytics disabled — risk scoring is in-process)
start_one mock_ehr          python -u -m services.mock_ehr
start_one mcp_clinical      python -u -m services.mcp_clinical

# Agents
start_one agent_extractor   python -u -m services.agent_extractor
start_one agent_validator   python -u -m services.agent_validator
start_one agent_normalizer  python -u -m services.agent_normalizer
start_one agent_monitor     python -u -m services.agent_monitor
start_one agent_summary     python -u -m services.agent_summary
start_one agent_rag         python -u -m services.agent_rag

# Host (+ optional Gradio on :8084)
if [[ "$GRADIO" -eq 1 ]]; then
  start_one orchestrator    python -u -m services.orchestrator --gradio
else
  start_one orchestrator    python -u -m services.orchestrator
fi

# HITL Streamlit
start_one hitl_dashboard    python -u -m services.hitl_dashboard

echo
if [[ "$NO_WAIT" -eq 1 ]]; then
  echo "Started without wait (--no-wait). Smoke later with:"
  echo "  ./scripts/smoke_ports.sh"
  exit 0
fi

echo "==> Waiting for health on FA5 ports..."
python - <<'PY'
from discharge_ai.lab.smoke import wait_until_ready, format_report
results = wait_until_ready(timeout_s=120.0, interval_s=1.5)
print(format_report(results))
raise SystemExit(0 if all(r.ok for r in results) else 1)
PY

echo
echo "Lab is up."
echo "  Host API / push :  http://127.0.0.1:8083"
echo "  Gradio UI       :  http://127.0.0.1:8084  (if --gradio)"
echo "  HITL Streamlit  :  http://127.0.0.1:8501"
echo "  Stop with       :  ./scripts/stop_lab.sh"
