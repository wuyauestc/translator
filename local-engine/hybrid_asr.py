"""
Parent-side manager for the persistent Phase 2.6 Hybrid ASR worker (`hybrid_asr_worker.py`).

Keeps `SenseVoice-Small-int8` (CPU ONNX) + `Qwen3-ASR-0.6B-bf16` (MLX Metal) warm in an isolated
child process so main `.venv` dependencies remain untouched and OS memory can be reclaimed instantly.
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE26_PYTHON = Path(os.environ.get("ECHOTALK_PHASE26_PYTHON", str(HERE / ".venv-phase26" / "bin" / "python")))
WORKER_SCRIPT = HERE / "hybrid_asr_worker.py"
MODELS_PHASE26_DIR = HERE / "models" / "phase26"
SENSEVOICE_DIR = Path(os.environ.get("ECHOTALK_SENSEVOICE_DIR", str(MODELS_PHASE26_DIR / "sensevoice-small-int8")))
QWEN3_ASR_DIR = Path(os.environ.get("ECHOTALK_QWEN_ASR_DIR", str(MODELS_PHASE26_DIR / "qwen3-asr-0.6b-bf16")))

HYBRID_MODEL_IDS = {"hybrid-phase26", "hybrid", "auto"}


def is_hybrid_requested(model_name: str) -> bool:
    m = (model_name or "").strip().lower()
    return m == "" or m in HYBRID_MODEL_IDS


def is_hybrid_available() -> bool:
    if not PHASE26_PYTHON.exists() or not WORKER_SCRIPT.exists():
        return False
    req_sv = ["model_quant.onnx", "config.yaml", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"]
    if any(not (SENSEVOICE_DIR / f).exists() for f in req_sv):
        return False
    return (QWEN3_ASR_DIR / "config.json").exists()


class HybridASRClient:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._last_worker_mem: dict[str, Any] = {}
        atexit.register(self.shutdown)

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        proc = subprocess.Popen(
            [str(PHASE26_PYTHON), str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line:
            err_tail = (proc.stderr.read() if proc.stderr else "").strip()
            proc.kill()
            raise RuntimeError(f"Hybrid ASR worker exited during startup: {err_tail[:300]}")
        ready = json.loads(ready_line)
        if not ready.get("ok") or not ready.get("ready"):
            proc.kill()
            raise RuntimeError(f"Hybrid ASR worker failed to initialize: {ready.get('error')}")
        self._proc = proc
        return proc

    def transcribe_16k(self, audio_16k: np.ndarray, target_lang: str) -> dict[str, Any]:
        wf = np.ascontiguousarray(audio_16k, dtype=np.float32)
        payload = json.dumps({
            "cmd": "transcribe",
            "targetLang": target_lang or "en",
            "pcmFloat32Base64": base64.b64encode(wf.tobytes()).decode("ascii"),
        })
        with self._lock:
            proc = self._ensure_started_locked()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(payload + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline().strip()
            if not line:
                self._proc = None
                raise RuntimeError("Hybrid ASR worker closed pipe unexpectedly")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error") or "Hybrid ASR worker error")
            if isinstance(resp.get("workerMemoryMb"), dict):
                self._last_worker_mem = resp["workerMemoryMb"]
            return resp

    def worker_memory_mb(self) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            return {}
        return dict(self._last_worker_mem)

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._last_worker_mem = {}
            if proc is None or proc.poll() is not None:
                return
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=1.5)
            except Exception:
                proc.kill()
