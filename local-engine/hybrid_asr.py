"""
Parent-side manager for the persistent Phase 2.6.1 Hybrid ASR worker (`hybrid_asr_worker.py`).

Hardening (P1-4):
  - Verifies complete local weight files (including non-empty *.safetensors shards), not just config.json.
  - Never attaches an unread `stderr=PIPE` (prevents OS pipe buffer deadlock under `gpu_lock`).
  - Enforces bounded startup & per-request deadlines via `select.select`, killing & reaping stuck workers.
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import select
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
STARTUP_TIMEOUT_SEC = 30.0
REQUEST_TIMEOUT_SEC = 20.0


def is_hybrid_requested(model_name: str) -> bool:
    m = (model_name or "").strip().lower()
    return m == "" or m in HYBRID_MODEL_IDS


def check_hybrid_readiness() -> tuple[bool, str]:
    if not PHASE26_PYTHON.exists():
        return False, f"Phase 2.6 python missing: {PHASE26_PYTHON}"
    if not WORKER_SCRIPT.exists():
        return False, f"Worker script missing: {WORKER_SCRIPT}"

    req_sv = ["model_quant.onnx", "config.yaml", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"]
    for fname in req_sv:
        fp = SENSEVOICE_DIR / fname
        if not fp.is_file() or fp.stat().st_size == 0:
            return False, f"SenseVoice file missing or empty: {fname}"

    cfg = QWEN3_ASR_DIR / "config.json"
    if not cfg.is_file() or cfg.stat().st_size == 0:
        return False, "Qwen3-ASR config.json missing or empty"

    idx_path = QWEN3_ASR_DIR / "model.safetensors.index.json"
    if idx_path.is_file() and idx_path.stat().st_size > 0:
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            shards = set((idx_data.get("weight_map") or {}).values())
            if not shards:
                return False, "Qwen3-ASR weight_map is empty"
            for sh in shards:
                sp = QWEN3_ASR_DIR / sh
                if not sp.is_file() or sp.stat().st_size == 0:
                    return False, f"Qwen3-ASR weight shard missing or empty: {sh}"
        except Exception as exc:
            return False, f"Qwen3-ASR index json invalid: {exc}"
    else:
        safetensors = [p for p in QWEN3_ASR_DIR.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0]
        if not safetensors:
            return False, "Qwen3-ASR *.safetensors weight file missing or empty"

    return True, "ok"


def is_hybrid_available() -> bool:
    ok, _ = check_hybrid_readiness()
    return ok


def _readline_with_deadline(stream, timeout_sec: float) -> str:
    ready, _, _ = select.select([stream], [], [], timeout_sec)
    if not ready:
        raise TimeoutError(f"Hybrid ASR worker timed out after {timeout_sec:.1f}s")
    return stream.readline()


def _terminate_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=2.0)
    except Exception:
        pass


class HybridASRClient:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._last_worker_mem: dict[str, Any] = {}
        self.last_error: str = ""
        atexit.register(self.shutdown)

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        # Inherit stderr (NEVER attach an unread PIPE that can block the child on >=64KB stderr logs!)
        proc = subprocess.Popen(
            [str(PHASE26_PYTHON), str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        try:
            assert proc.stdout is not None
            ready_line = _readline_with_deadline(proc.stdout, STARTUP_TIMEOUT_SEC).strip()
            if not ready_line:
                raise RuntimeError("Hybrid ASR worker exited during startup")
            ready = json.loads(ready_line)
            if not ready.get("ok") or not ready.get("ready"):
                raise RuntimeError(f"Hybrid ASR worker failed to initialize: {ready.get('error')}")
        except Exception as exc:
            _terminate_proc(proc)
            self._proc = None
            self.last_error = str(exc)
            raise

        self._proc = proc
        self.last_error = ""
        return proc

    def transcribe_16k(self, audio_16k: np.ndarray, target_lang: str, timeout_sec: float = REQUEST_TIMEOUT_SEC) -> dict[str, Any]:
        wf = np.ascontiguousarray(audio_16k, dtype=np.float32)
        payload = json.dumps({
            "cmd": "transcribe",
            "targetLang": target_lang or "en",
            "pcmFloat32Base64": base64.b64encode(wf.tobytes()).decode("ascii"),
        })
        with self._lock:
            proc = self._ensure_started_locked()
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
                line = _readline_with_deadline(proc.stdout, timeout_sec).strip()
                if not line:
                    raise RuntimeError("Hybrid ASR worker closed stdout unexpectedly")
                resp = json.loads(line)
                if not resp.get("ok"):
                    raise RuntimeError(resp.get("error") or "Hybrid ASR worker inference error")
                if isinstance(resp.get("workerMemoryMb"), dict):
                    self._last_worker_mem = resp["workerMemoryMb"]
                self.last_error = ""
                return resp
            except Exception as exc:
                _terminate_proc(proc)
                self._proc = None
                self._last_worker_mem = {}
                self.last_error = str(exc)
                raise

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
                _terminate_proc(proc)
