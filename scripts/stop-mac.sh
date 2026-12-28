#!/usr/bin/env bash
set -euo pipefail

echo "正在停止 EchoTalk 主服务 (3890) 与本地离线 MLX 引擎 (3891)..."

for port in 3890 3891; do
  pids=$(lsof -ti tcp:$port 2>/dev/null || true)
  if [ -n "$pids" ]; then
    echo "  停止端口 $port (PID: $pids)"
    kill $pids 2>/dev/null || true
  else
    echo "  端口 $port 未运行"
  fi
done

echo "✅ EchoTalk 所有本地服务已停止。"
