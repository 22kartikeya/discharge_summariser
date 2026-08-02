#!/usr/bin/env bash
# Stop processes started by ./scripts/run_lab.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT/data/reports/logs"
PID_FILE="$LOG_DIR/lab.pids"

stop_pid() {
  local name="$1"
  local pid="$2"
  if [[ -z "$pid" ]]; then
    return 0
  fi
  if kill -0 "$pid" 2>/dev/null; then
    echo "==> stop $name (pid=$pid)"
    kill "$pid" 2>/dev/null || true
    # Give uvicorn/streamlit a moment, then force
    for _ in 1 2 3 4 5; do
      if ! kill -0 "$pid" 2>/dev/null; then
        return 0
      fi
      sleep 0.4
    done
    kill -9 "$pid" 2>/dev/null || true
  else
    echo "==> $name already gone (pid=$pid)"
  fi
}

if [[ -f "$PID_FILE" ]]; then
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "$line" ]] && continue
    name="${line%%:*}"
    pid="${line##*:}"
    stop_pid "$name" "$pid"
  done < "$PID_FILE"
  : > "$PID_FILE"
else
  echo "No PID file at $PID_FILE"
fi

# Best-effort: free FA5 ports if orphans remain (macOS / Linux)
PORTS=(8050 8200 8100 8101 8102 8103 8104 8105 8083 8084 8501)
for port in "${PORTS[@]}"; do
  if command -v lsof >/dev/null 2>&1; then
    pids="$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "${pids}" ]]; then
      echo "==> freeing :$port → $pids"
      # shellcheck disable=SC2086
      kill $pids 2>/dev/null || true
      sleep 0.2
      # shellcheck disable=SC2086
      kill -9 $pids 2>/dev/null || true
    fi
  fi
done

echo "Lab stopped."
