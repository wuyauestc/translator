#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/local-engine"

if [ ! -x ".venv/bin/python" ]; then
  echo "创建本地 Python 3.12 MLX 虚拟环境..."
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi

exec .venv/bin/python server.py
