#!/usr/bin/env bash
# Explicit one-time offline model installation & integrity check script.
# Daily runtime (scripts/run-mac.sh) enforces HF_HUB_OFFLINE=1 and never auto-downloads weights!
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/local-engine"

if [ ! -x ".venv/bin/python" ]; then
  echo "1/4 创建 Python 3.12 MLX 虚拟环境..."
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi

mkdir -p models
LLM_MODEL="${ECHOTALK_LLM_MODEL:-mlx-community/Qwen3-4B-4bit}"
WHISPER_MODEL="${ECHOTALK_WHISPER_MODEL:-mlx-community/whisper-large-v3-turbo}"

.venv/bin/python - <<PY
import os, urllib.request
from huggingface_hub import snapshot_download

print("2/4 下载 Whisper 离线权重:", "$WHISPER_MODEL")
p1 = snapshot_download("$WHISPER_MODEL")
assert os.path.isdir(p1), "Whisper 权重目录校验失败"
print("  ✅ Whisper 已就绪:", p1)

print("3/4 下载本地智者 LLM 权重:", "$LLM_MODEL")
p2 = snapshot_download("$LLM_MODEL")
assert os.path.isdir(p2), "LLM 权重目录校验失败"
print("  ✅ LLM 已就绪:", p2)

print("4/4 校验/下载 Kokoro-82M ONNX 语音权重...")
proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
opener = urllib.request.build_opener(*handlers)
for fname, min_bytes, url in [
    ("models/kokoro-v1.0.onnx", 200_000_000, "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"),
    ("models/voices-v1.0.bin", 10_000_000, "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"),
]:
    if os.path.exists(fname) and os.path.getsize(fname) >= min_bytes:
        print(f"  ✅ 已存在且完整: {fname} ({os.path.getsize(fname)//1048576} MB)")
        continue
    print("  正在下载", fname, "...")
    with opener.open(url, timeout=300) as r, open(fname + ".tmp", "wb") as f:
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
    assert os.path.getsize(fname + ".tmp") >= min_bytes, f"{fname} 完整性校验失败"
    os.replace(fname + ".tmp", fname)
    print(f"  ✅ 下载并校验完成: {fname} ({os.path.getsize(fname)//1048576} MB)")
print("🎉 主环境模型校验完成！正在配置 Phase 2.6 双引擎混说识别环境 (.venv-phase26)...")
PY

if [ ! -x ".venv-phase26/bin/python" ]; then
  echo "5/5 创建 Phase 2.6 混说识别独立虚拟环境 (.venv-phase26)..."
  uv venv --python 3.12 .venv-phase26
  uv pip install --python .venv-phase26/bin/python "qwen3-asr-mlx>=0.3.0" "funasr-onnx>=0.4.0" "onnxruntime>=1.19" "soundfile>=0.12" "psutil>=6.0" "huggingface-hub>=0.25" "tokenizers>=0.20,<1.0"
fi

.venv-phase26/bin/python - <<'PY2'
from pathlib import Path
from huggingface_hub import snapshot_download

p26 = Path("models/phase26")
p26.mkdir(parents=True, exist_ok=True)

sv_dir = p26 / "sensevoice-small-int8"
print("  校验/续传 SenseVoice-Small int8 ONNX 本地权重...")
snapshot_download("FunAudioLLM/SenseVoiceSmall-onnx", local_dir=str(sv_dir))
assert (sv_dir / "model_quant.onnx").is_file() and (sv_dir / "model_quant.onnx").stat().st_size > 0, "SenseVoice model_quant.onnx 缺失"
print("  ✅ SenseVoice-Small int8 已就绪:", sv_dir)

qw_dir = p26 / "qwen3-asr-0.6b-bf16"
print("  校验/续传 Qwen3-ASR-0.6B-bf16 MLX 本地权重...")
snapshot_download("mlx-community/Qwen3-ASR-0.6B-bf16", local_dir=str(qw_dir))
assert any(p.stat().st_size > 0 for p in qw_dir.glob("*.safetensors")), "Qwen3-ASR *.safetensors 权重文件缺失"
print("  ✅ Qwen3-ASR-0.6B-bf16 已就绪:", qw_dir)
print("🎉 全部离线模型下载与完整性校验完成！日常运行将默认使用 HF_HUB_OFFLINE=1 纯离线启动。")
PY2
