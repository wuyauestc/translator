#!/usr/bin/env bash
# Daily local offline engine launcher: defaults to HF_HUB_OFFLINE=1 (zero auto-download).
# Run scripts/download-offline-models.sh once beforehand to install & verify weights.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/local-engine"

if [ ! -x ".venv/bin/python" ]; then
  echo "❌ 尚未安装本地离线推理环境，请先运行显式安装脚本：./scripts/download-offline-models.sh"
  exit 1
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
exec .venv/bin/python server.py
