#!/usr/bin/env bash
set -euo pipefail

export OMP_WAIT_POLICY=PASSIVE
export KMP_BLOCKTIME=0

HOST="${PLATE_HOST:-127.0.0.1}"
PORT="${PLATE_PORT:-8000}"

while true; do
  set +e
  .venv/bin/python -m uvicorn web.server:app --host "$HOST" --port "$PORT"
  rc=$?
  set -e
  if [ "$rc" -eq 88 ]; then
    echo "[start.sh] Restarting after exit code 88..."
    sleep 2
    continue
  fi
  exit "$rc"
done
