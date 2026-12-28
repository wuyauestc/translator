#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/go/bin:$PATH"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p dist
go build -o dist/echotalk ./cmd/echotalk

LOCAL_PID=""
if [ -x "$ROOT_DIR/local-engine/.venv/bin/python" ]; then
  if ! curl -sf http://127.0.0.1:3891/health >/dev/null 2>&1; then
    echo "Starting EchoTalk Local Offline MLX + Praat Engine (127.0.0.1:3891, HF_HUB_OFFLINE=1)..."
    # Daily runtime is strictly offline by default; use scripts/download-offline-models.sh for explicit model downloads!
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
      "$ROOT_DIR/local-engine/.venv/bin/python" "$ROOT_DIR/local-engine/server.py" >/tmp/echotalk-local-engine.log 2>&1 &
    LOCAL_PID=$!
    trap 'if [ -n "$LOCAL_PID" ]; then kill "$LOCAL_PID" 2>/dev/null || true; fi' EXIT
  fi
fi

echo "Starting EchoTalk..."
"$ROOT_DIR/dist/echotalk" --port 3890
