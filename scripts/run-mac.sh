#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/go/bin:$PATH"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p dist
go build -o dist/echotalk ./cmd/echotalk
echo "Starting EchoTalk..."
exec "$ROOT_DIR/dist/echotalk" --port 3890
