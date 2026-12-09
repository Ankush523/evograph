#!/usr/bin/env bash
# Classroom demo watchdog. From the repo root, after .venv and dashboard npm install:
#   bash scripts/dev_stack.sh
#
# Binds FastAPI on port 8000 and Next.js on port 3000. Before the first bind, and
# again before any relaunch, it kills whatever is already listening on that port
# (zombie cleanup) so a stale process cannot hold it.
#
# It then polls API /health and the dashboard root every POLL_SECONDS (default 3).
# If either check fails, that process is killed, its port is cleared, and it is
# started again. The script stays in the foreground until Ctrl-C.
#
# After sourcing .env, classroom wiring is forced so the API does not follow a
# different EVOGRAPH_DB (the full atlas file is data/evograph.db). Leave
# NEXT_PUBLIC_API_URL unset so the browser uses the Next.js /api proxy
# instead of calling port 8000 directly.
#   EVOGRAPH_DB=./data/classroom_demo.db
#   EVOGRAPH_TASKS_FIXTURE=env/fixtures/classroom_demo_tasks.json
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

API_URL="${API_URL:-http://127.0.0.1:8000}"
DASH_URL="${DASH_URL:-http://127.0.0.1:3000}"
POLL_SECONDS="${POLL_SECONDS:-3}"
API_PID=""
DASH_PID=""
# Preserve an explicit shell override even when .env supplies its own default.
OFFLINE_OVERRIDE="${EVOGRAPH_OFFLINE:-}"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
# This launcher is for the classroom demo. `.env` often sets `evograph.db` (v1);
# always wire the API to the reset-friendly classroom database.
export EVOGRAPH_DB="./data/classroom_demo.db"
export EVOGRAPH_TASKS_FIXTURE="env/fixtures/classroom_demo_tasks.json"
export EVOGRAPH_OFFLINE="${OFFLINE_OVERRIDE:-${EVOGRAPH_OFFLINE:-true}}"

free_port() {
  local port="$1"
  local pids
  pids="$(lsof -nP -tiTCP:"${port}" -sTCP:LISTEN 2>/dev/null || true)"
  if [ -n "$pids" ]; then
    echo "Clearing port ${port} (pids: ${pids})"
    # shellcheck disable=SC2086
    kill -9 ${pids} 2>/dev/null || true
    sleep 0.3
  fi
}

api_healthy() {
  curl -sf --max-time 2 "${API_URL}/health" >/dev/null 2>&1
}

dash_healthy() {
  curl -sf --max-time 2 "${DASH_URL}/" >/dev/null 2>&1
}

wait_until() {
  local label="$1"
  local check="$2"
  local i
  for i in $(seq 1 80); do
    if "$check"; then
      return 0
    fi
    sleep 0.25
  done
  echo "${label} failed to become healthy within 20s." >&2
  return 1
}

start_api() {
  if [ ! -x "${ROOT}/.venv/bin/python" ]; then
    echo "Missing .venv — create the virtualenv first." >&2
    return 1
  fi
  echo "Starting FastAPI on ${API_URL} (DB=${EVOGRAPH_DB})…"
  "${ROOT}/.venv/bin/python" -m api.main &
  API_PID=$!
}

start_dash() {
  echo "Starting Next.js dashboard on ${DASH_URL} …"
  (
    cd "${ROOT}/dashboard"
    exec npm run dev
  ) &
  DASH_PID=$!
}

stop_pid() {
  local pid="$1"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
  fi
}

relaunch_api() {
  echo "API dropped — relaunching."
  stop_pid "$API_PID"
  API_PID=""
  free_port 8000
  start_api
  wait_until "FastAPI" api_healthy
}

relaunch_dash() {
  echo "Dashboard dropped — relaunching."
  stop_pid "$DASH_PID"
  DASH_PID=""
  free_port 3000
  start_dash
  wait_until "Dashboard" dash_healthy
}

cleanup() {
  echo "Stopping dev stack…"
  stop_pid "$API_PID"
  stop_pid "$DASH_PID"
  free_port 8000
  free_port 3000
}
trap cleanup EXIT INT TERM

echo "Clearing stale listeners before bind…"
free_port 8000
free_port 3000

start_api
wait_until "FastAPI" api_healthy
echo "FastAPI is up (pid ${API_PID})."

start_dash
wait_until "Dashboard" dash_healthy
echo "Dashboard is up (pid ${DASH_PID}). Watching every ${POLL_SECONDS}s."

while true; do
  sleep "$POLL_SECONDS"
  if ! api_healthy; then
    relaunch_api || true
  fi
  if ! dash_healthy; then
    relaunch_dash || true
  fi
done
