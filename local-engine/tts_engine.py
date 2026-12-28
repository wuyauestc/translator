"""
EchoTalk Local Offline TTS Engine
Primary: Kokoro-82M ONNX (natural human-grade US/UK English when model files present)
Fallback: 100% offline macOS native `say` (Samantha / Daniel / Kyoko / Tingting) — ZERO external network!
Phase 2.5 Honesty Contract: Always returns the ACTUAL backend used (`local-kokoro` vs `local-macos-say`).
"""

from __future__ import annotations

import io
import os
import platform
import re
import subprocess
import tempfile
import threading
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

MODEL_DIR = Path(__file__).resolve().parent / "models"
KOKORO_MODEL = MODEL_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES = MODEL_DIR / "voices-v1.0.bin"

RE_KANA = re.compile(r"[\u3040-\u30FF]")
RE_CJK = re.compile(r"[\u4E00-\u9FFF]")


def resolve_tts_lang(text: str, target_lang: str = "en") -> tuple[str, str]:
    """
    Normalize Unicode width/halfwidth-katakana (NFKC, e.g. 'ﾊｼ' -> 'ハシ') and route to a single
    coherent local voice language without hardcoded Kanji wordlists:
      - Kana present -> 'ja'
      - Shared CJK Han without Kana -> follows context target_lang ('ja' when practicing Japanese, else 'zh')
      - Otherwise -> 'zh' if target_lang is Chinese and no Latin letters, else 'en'
    """
    clean = unicodedata.normalize("NFKC", (text or "").strip())
    if not clean:
        return "", "en"
    if RE_KANA.search(clean):
        return clean, "ja"
    if RE_CJK.search(clean):
        return clean, ("ja" if target_lang == "ja" else "zh")
    if target_lang in ("zh", "zh-CN") and not re.search(r"[A-Za-z]", clean):
        return clean, "zh"
    return clean, "en"


class LocalTTSEngine:
    resolve_tts_lang = staticmethod(resolve_tts_lang)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kokoro = None
        self._kokoro_tried = False
        self.active_backend = "local-macos-say"

    def _ensure_kokoro(self):
        if self._kokoro is not None:
            return self._kokoro
        if self._kokoro_tried:
            return None
        with self._lock:
            if self._kokoro is not None or self._kokoro_tried:
                return self._kokoro
            self._kokoro_tried = True
            if KOKORO_MODEL.exists() and KOKORO_VOICES.exists():
                try:
                    from kokoro_onnx import Kokoro
                    self._kokoro = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
                    self.active_backend = "local-kokoro (EN) + local-macos-say (JA fallback)"
                except Exception as exc:
                    print(f"[local-tts] kokoro-onnx load skipped ({exc}), using offline macOS say")
                    self._kokoro = None
        return self._kokoro

    def status_name(self) -> str:
        self._ensure_kokoro()
        return self.active_backend

    def synthesize_pcm24k_with_meta(
        self, text: str, lang: str = "en", accent: str = "us", voice: str = ""
    ) -> tuple[np.ndarray, int, str]:
        """Return (int16_samples, sample_rate, actual_backend) completely offline."""
        clean, eff_lang = resolve_tts_lang(text, lang)
        if not clean:
            return np.zeros(0, dtype=np.int16), 24000, "none"

        kokoro = self._ensure_kokoro()
        if kokoro is not None and eff_lang == "en":
            try:
                if accent == "uk":
                    k_lang = "en-gb"
                    k_voice = voice if voice.startswith("b") else "bf_emma"
                else:
                    k_lang = "en-us"
                    k_voice = voice if voice.startswith(("a", "b")) else "af_heart"

                with self._lock:
                    samples, sr = kokoro.create(clean, voice=k_voice, speed=1.0, lang=k_lang)
                if samples is not None and len(samples) > 400:
                    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
                    return pcm, int(sr), "local-kokoro"
            except Exception as exc:
                print(f"[local-tts] kokoro fallback for lang={eff_lang}: {exc}")

        pcm, sr = self._macos_say_pcm(clean, lang=eff_lang, accent=accent, sample_rate=24000)
        return pcm, sr, "local-macos-say"

    def synthesize_pcm24k(self, text: str, lang: str = "en", accent: str = "us", voice: str = "") -> tuple[np.ndarray, int]:
        pcm, sr, _ = self.synthesize_pcm24k_with_meta(text, lang=lang, accent=accent, voice=voice)
        return pcm, sr

    def synthesize_wav_with_meta(self, text: str, lang: str = "en", accent: str = "us", voice: str = "") -> tuple[bytes, str]:
        pcm, sr, backend = self.synthesize_pcm24k_with_meta(text, lang=lang, accent=accent, voice=voice)
        buf = io.BytesIO()
        sf.write(buf, pcm, sr, subtype="PCM_16", format="WAV")
        return buf.getvalue(), backend

    def synthesize_wav(self, text: str, lang: str = "en", accent: str = "us", voice: str = "") -> bytes:
        wav, _ = self.synthesize_wav_with_meta(text, lang=lang, accent=accent, voice=voice)
        return wav

    def _macos_say_pcm(self, text: str, lang: str, accent: str, sample_rate: int = 24000) -> tuple[np.ndarray, int]:
        if platform.system() != "Darwin":
            raise RuntimeError("Offline macOS say fallback only available on macOS; download Kokoro ONNX weights first.")
        v = "Samantha"
        if lang == "ja":
            v = "Kyoko"
        elif lang in ("zh", "zh-CN"):
            v = "Tingting"
        elif accent == "uk":
            v = "Daniel"

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_path = tf.name
        try:
            res = subprocess.run(
                ["say", "-v", v, text, "-o", tmp_path, f"--data-format=LEI16@{sample_rate}"],
                capture_output=True,
                timeout=12,
            )
            if res.returncode != 0:
                subprocess.run(
                    ["say", text, "-o", tmp_path, f"--data-format=LEI16@{sample_rate}"],
                    check=True,
                    capture_output=True,
                    timeout=12,
                )
            data, sr = sf.read(tmp_path, dtype="int16", always_2d=False)
            if data.ndim > 1:
                data = data[:, 0]
            return np.ascontiguousarray(data, dtype=np.int16), int(sr)
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
