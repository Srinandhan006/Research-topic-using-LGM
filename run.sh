#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if command -v python3 >/dev/null 2>&1; then
  SYSTEM_PYTHON="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  SYSTEM_PYTHON="$(command -v python)"
else
  echo "Python 3.11 or newer is required." >&2
  exit 1
fi
if ! "$SYSTEM_PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "Python 3.11 or newer is required. Found: $($SYSTEM_PYTHON --version)" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1 || ! node -e 'process.exit(Number(process.versions.node.split(".")[0]) >= 20 ? 0 : 1)'; then
  echo "Node.js 20 or newer is required." >&2
  exit 1
fi

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "Creating the project Python environment..."
  "$SYSTEM_PYTHON" -m venv "$ROOT/.venv"
fi
PYTHON="$ROOT/.venv/bin/python"
if ! "$PYTHON" -c 'import fastapi, numpy, pydantic, uvicorn' >/dev/null 2>&1; then
  echo "Installing Python dependencies (internet is needed on first run)..."
  "$PYTHON" -m pip install -r "$ROOT/requirements.txt"
fi
if [[ ! -x "$ROOT/frontend/node_modules/.bin/vite" ]]; then
  echo "Installing frontend dependencies (internet is needed on first run)..."
  npm install --prefix "$ROOT/frontend"
fi

API_PORT="${API_PORT:-8002}"
API_HOST="${API_HOST:-127.0.0.1}"
"$PYTHON" -m uvicorn backend.app:app --host "$API_HOST" --port "$API_PORT" &
API_PID=$!
WEB_PID=""
stop_services() {
  trap - INT TERM EXIT
  if [[ -n "$WEB_PID" ]]; then kill "$WEB_PID" 2>/dev/null || true; fi
  kill "$API_PID" 2>/dev/null || true
  wait "$API_PID" 2>/dev/null || true
  if [[ -n "$WEB_PID" ]]; then wait "$WEB_PID" 2>/dev/null || true; fi
}
trap stop_services INT TERM EXIT

echo "Loading Cora and loading or training the saved word-feature model..."
ready=0
for _ in $(seq 1 120); do
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "The API stopped during startup. See the error above." >&2
    exit 1
  fi
  if "$PYTHON" -c "import urllib.request; urllib.request.urlopen('http://${API_HOST}:${API_PORT}/api/health', timeout=1)" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  echo "The API did not become ready within 120 seconds." >&2
  exit 1
fi

VITE_API_PROXY_TARGET="http://${API_HOST}:${API_PORT}" npm --prefix "$ROOT/frontend" run dev -- --host 127.0.0.1 &
WEB_PID=$!
echo "Cora Graph Lab is running at http://localhost:5173"
echo "API documentation: http://localhost:${API_PORT}/docs"
wait "$WEB_PID"
