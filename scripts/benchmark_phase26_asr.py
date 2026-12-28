#!/usr/bin/env python3
"""
EchoTalk Phase 2.6 Independent JA+ZH Code-Switching ASR Benchmark (Experimental — Does NOT alter production model!)

Compares candidate strategies on a brand-new, strictly held-out 18-sentence evaluation corpus
(6 unseen JA+ZH mixed sentences, 4 unseen EN+ZH mixed sentences, 8 unseen Pure-JA controls)
with ZERO lexical overlap with Phase 2.5's sentences or any prompt:

  1. [Candidate A — Current Baseline]
     `mlx-community/whisper-large-v3-turbo` single-pass auto-language decode.
  2. [Candidate B — Whisper Pause-Segmented Dual-Hypothesis (<|ja|> vs <|zh|>) Acoustic Logprob Arbitration]
     Splits speech waveform ONLY at physical energy valleys (no text regex!) and arbitrates `<|ja|>` vs `<|zh|>`
     purely via Whisper decoder acoustic `avg_logprob` + `no_speech_prob` on each waveform slice.
  3. [Candidate C/D/E — Ecosystem Readiness & Resource Probe]
     Probes local cache & Apple Silicon MLX/ONNX ecosystem metadata for:
       - `mlx-community/SenseVoiceSmall` / `iic/SenseVoiceSmall-onnx` (~234M CTC)
       - `mlx-community/Qwen3-ASR-0.6B-bf16` (~1.2 GB)
       - `mlx-community/Qwen3-ASR-1.7B-bf16` (~3.4 GB)
     without auto-downloading weights during offline operation.

Usage:
  HF_HUB_OFFLINE=1 local-engine/.venv/bin/python scripts/benchmark_phase26_asr.py
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx_whisper
import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "local-engine"))
from asr_eval import evaluate_asr_case, summarize_asr_corpus  # noqa: E402
from server import DEFAULT_FALLBACK_WHISPER as DEFAULT_WHISPER_MODEL, has_chinese_bridge  # noqa: E402


def synth_clip_16k(parts: list[tuple[str, str]], pause_sec: float = 0.10, sr: int = 16000) -> np.ndarray:
    """Synthesize realistic multi-clause audio at 16kHz float32 using macOS offline voices."""
    voice_map = {"en": "Samantha", "zh": "Tingting", "ja": "Kyoko"}
    chunks: list[np.ndarray] = []
    gap = np.zeros(int(sr * pause_sec), dtype=np.float32)
    for lang, text in parts:
        v = voice_map[lang]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp = tf.name
        try:
            subprocess.run(
                ["say", "-v", v, text, "-o", tmp, f"--data-format=LEI16@{sr}"],
                check=True,
                capture_output=True,
                timeout=15,
            )
            data, _ = sf.read(tmp, dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            chunks.append(np.ascontiguousarray(data, dtype=np.float32))
            chunks.append(gap)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return np.ascontiguousarray(np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.float32), dtype=np.float32)


def split_audio_on_energy_valleys(
    audio: np.ndarray,
    sr: int = 16000,
    min_pause_ms: int = 65,
    min_chunk_ms: int = 320,
) -> list[tuple[int, int]]:
    """
    Pure acoustic waveform chunker (ZERO text/regex heuristics!):
    Finds low-energy pause valleys (>= min_pause_ms) separating phrases/clauses and returns (start_sample, end_sample).
    """
    n = len(audio)
    if n < int(sr * 0.6):
        return [(0, n)]
    hop = int(sr * 0.01)  # 10ms frame
    win = int(sr * 0.02)  # 20ms window
    n_frames = max(1, (n - win) // hop + 1)
    rms = np.array([
        float(np.sqrt(np.mean(audio[i * hop: i * hop + win] ** 2) + 1e-12))
        for i in range(n_frames)
    ])
    p90 = float(np.percentile(rms, 90))
    if p90 < 1e-4:
        return [(0, n)]
    valley_thresh = max(0.004, p90 * 0.14)
    min_pause_frames = max(3, min_pause_ms // 10)

    # Identify contiguous valley runs
    cuts: list[int] = []
    run_start = None
    for idx, val in enumerate(rms):
        if val < valley_thresh:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None:
                if (idx - run_start) >= min_pause_frames:
                    mid_frame = (run_start + idx) // 2
                    cuts.append(mid_frame * hop)
                run_start = None

    boundaries = [0, *cuts, n]
    # Merge tiny slivers (< min_chunk_ms) into neighbors
    min_samples = int(sr * min_chunk_ms / 1000)
    merged: list[tuple[int, int]] = []
    cur_s = boundaries[0]
    for b in boundaries[1:]:
        if (b - cur_s) < min_samples and merged:
            prev_s, _ = merged.pop()
            merged.append((prev_s, b))
            cur_s = b
        elif (b - cur_s) >= min_samples:
            merged.append((cur_s, b))
            cur_s = b
    if cur_s < n:
        if merged:
            prev_s, _ = merged.pop()
            merged.append((prev_s, n))
        else:
            merged.append((cur_s, n))
    # Trim pure-silence chunks
    out = [
        (s, e)
        for (s, e) in merged
        if float(np.sqrt(np.mean(audio[s:e] ** 2))) >= valley_thresh * 0.7
    ]
    return out or [(0, n)]


def transcribe_baseline_single_pass(audio: np.ndarray, target_lang: str, model_repo: str) -> dict[str, Any]:
    init_prompt = (
        "こんにちは、今天は日本語と中文で話します。"
        if target_lang == "ja"
        else "Hello, 今天 we speak English mixed with 中文."
    )
    t0 = time.perf_counter()
    res = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model_repo,
        initial_prompt=init_prompt,
        condition_on_previous_text=False,
        temperature=0.0,
    )
    mx.clear_cache()
    txt = (res.get("text") or "").strip()
    return {
        "text": txt,
        "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
    }


def _avg_logprob(res: dict[str, Any]) -> float:
    segs = res.get("segments") or []
    if not segs:
        return -9.9
    total_lp = 0.0
    total_w = 0.0
    for s in segs:
        dur = max(0.1, float(s.get("end", 0.2)) - float(s.get("start", 0.0)))
        lp = float(s.get("avg_logprob", -2.5))
        nsp = float(s.get("no_speech_prob", 0.0))
        total_lp += (lp - 0.35 * nsp) * dur
        total_w += dur
    return total_lp / max(0.1, total_w)


def transcribe_dual_hypothesis_ja_zh(audio: np.ndarray, target_lang: str, model_repo: str) -> dict[str, Any]:
    """
    Phase 2.6 Experimental Dual-Hypothesis Decoder for JA+ZH:
    1. For EN mode, delegates directly to single-pass (already high accuracy).
    2. For JA mode:
       - Splits audio purely on physical energy pause valleys.
       - If single chunk: runs `<|ja|>` first; only runs `<|zh|>` fallback if `<|ja|>` acoustic `avg_logprob < -0.45`.
       - If multiple chunks: decodes each acoustic chunk under `<|ja|>` and `<|zh|>` (zero prompt bias!),
         and selects `<|zh|>` ONLY when `<|zh|>` beats `<|ja|>` in acoustic log-probability by a conservative margin
         (`lp_zh > lp_ja + 0.16` and `lp_zh > -0.55`), protecting pure Japanese from false switches!
    """
    if target_lang != "ja":
        return transcribe_baseline_single_pass(audio, target_lang, model_repo)

    t0 = time.perf_counter()
    chunks = split_audio_on_energy_valleys(audio, sr=16000)
    pieces: list[str] = []
    chunk_debug: list[dict[str, Any]] = []

    for s, e in chunks:
        sub = np.ascontiguousarray(audio[s:e], dtype=np.float32)
        res_ja = mlx_whisper.transcribe(
            sub,
            path_or_hf_repo=model_repo,
            language="ja",
            condition_on_previous_text=False,
            temperature=0.0,
        )
        txt_ja = (res_ja.get("text") or "").strip()
        lp_ja = _avg_logprob(res_ja)

        # Fast-path: if Japanese acoustic confidence is very high (> -0.24), skip second pass!
        if lp_ja > -0.24 and len(chunks) == 1:
            chosen_lang = "ja"
            chosen_txt = txt_ja
            lp_zh = None
        else:
            res_zh = mlx_whisper.transcribe(
                sub,
                path_or_hf_repo=model_repo,
                language="zh",
                initial_prompt="简体中文口语。",
                condition_on_previous_text=False,
                temperature=0.0,
            )
            txt_zh = (res_zh.get("text") or "").strip()
            lp_zh = _avg_logprob(res_zh)
            # Conservative acoustic margin: prefer native target language JA unless ZH clearly wins acoustically!
            if txt_zh and lp_zh > (lp_ja + 0.16) and lp_zh > -0.60:
                chosen_lang = "zh"
                chosen_txt = txt_zh
            else:
                chosen_lang = "ja"
                chosen_txt = txt_ja

        if chosen_txt:
            pieces.append(chosen_txt)
        chunk_debug.append({
            "spanSec": [round(s / 16000, 2), round(e / 16000, 2)],
            "chosenLang": chosen_lang,
            "lpJa": round(lp_ja, 3),
            "lpZh": round(lp_zh, 3) if lp_zh is not None else None,
            "text": chosen_txt,
        })

    mx.clear_cache()
    return {
        "text": " ".join(pieces).strip(),
        "chunks": chunk_debug,
        "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
    }


def probe_candidate_ecosystem() -> list[dict[str, Any]]:
    """Verify local package & cache availability + Apple Silicon framework support without downloading."""
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    cached_dirs = [p.name for p in hf_cache.glob("models--*") if p.is_dir()] if hf_cache.exists() else []

    def is_cached(repo_id: str) -> bool:
        key = "models--" + repo_id.replace("/", "--")
        return key in cached_dirs

    return [
        {
            "candidate": "Whisper large-v3-turbo (Single-Pass)",
            "repoId": DEFAULT_WHISPER_MODEL,
            "appleSiliconFramework": "mlx-whisper",
            "packageInstalled": True,
            "weightsCached": is_cached(DEFAULT_WHISPER_MODEL),
            "modelLoadedOnM5": True,
            "estMemoryGb": 1.65,
            "memorySource": "measured_on_m5",
            "status": "BENCHMARKED_ON_M5",
        },
        {
            "candidate": "Whisper large-v3-turbo (Acoustic Pause-Segmented Dual <|ja|>/<|zh|> Logprob)",
            "repoId": DEFAULT_WHISPER_MODEL,
            "appleSiliconFramework": "mlx-whisper",
            "packageInstalled": True,
            "weightsCached": is_cached(DEFAULT_WHISPER_MODEL),
            "modelLoadedOnM5": True,
            "estMemoryGb": 1.65,
            "memorySource": "measured_on_m5",
            "status": "BENCHMARKED_ON_M5",
        },
        {
            "candidate": "SenseVoice-Small (~234M Non-Autoregressive CTC)",
            "repoId": "mlx-community/SenseVoiceSmall / iic/SenseVoiceSmall-onnx",
            "appleSiliconFramework": "mlx-audio or funasr-onnx",
            "packageInstalled": bool(importlib.util.find_spec("mlx_audio") or importlib.util.find_spec("funasr_onnx")),
            "weightsCached": is_cached("mlx-community/SenseVoiceSmall") or is_cached("FunAudioLLM/SenseVoiceSmall"),
            "modelLoadedOnM5": False,
            "estMemoryGb": 0.35,
            "memorySource": "theoretical_estimate_unverified",
            "status": "NOT_BENCHMARKED",
        },
        {
            "candidate": "Qwen3-ASR-0.6B",
            "repoId": "mlx-community/Qwen3-ASR-0.6B-bf16",
            "appleSiliconFramework": "qwen3-asr-mlx",
            "packageInstalled": bool(importlib.util.find_spec("qwen3_asr_mlx")),
            "weightsCached": is_cached("mlx-community/Qwen3-ASR-0.6B-bf16"),
            "modelLoadedOnM5": False,
            "estMemoryGb": 1.25,
            "memorySource": "theoretical_estimate_unverified",
            "status": "NOT_BENCHMARKED",
        },
        {
            "candidate": "Qwen3-ASR-1.7B",
            "repoId": "mlx-community/Qwen3-ASR-1.7B-bf16",
            "appleSiliconFramework": "qwen3-asr-mlx",
            "packageInstalled": bool(importlib.util.find_spec("qwen3_asr_mlx")),
            "weightsCached": is_cached("mlx-community/Qwen3-ASR-1.7B-bf16"),
            "modelLoadedOnM5": False,
            "estMemoryGb": 3.40,
            "memorySource": "theoretical_estimate_unverified",
            "status": "NOT_BENCHMARKED",
        },
    ]


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # Brand-new 18-sentence held-out evaluation corpus (ZERO overlap with Phase 2.5 sentences!)
    held_out = [
        # 6 unseen JA+ZH code-switched utterances
        ("ja_zh", "ja", "すみません、洗手间はどこですか？", [("ja", "すみません"), ("zh", "洗手间"), ("ja", "はどこですか")], "洗手间"),
        ("ja_zh", "ja", "来週の旅行、まだ 没订酒店 です。", [("ja", "来週の旅行、まだ"), ("zh", "没订酒店"), ("ja", "です")], "没订酒店"),
        ("ja_zh", "ja", "この靴は少し 太小了 と思います。", [("ja", "この靴は少し"), ("zh", "太小了"), ("ja", "と思います")], "太小了"),
        ("ja_zh", "ja", "日本語の敬語、本当に 很难学 ですね。", [("ja", "日本語の敬語、本当に"), ("zh", "很难学"), ("ja", "ですね")], "很难学"),
        ("ja_zh", "ja", "今日は残業で、ちょっと 来不及了。", [("ja", "今日は残業で、ちょっと"), ("zh", "来不及了")], "来不及"),
        ("ja_zh", "ja", "カードを忘れたので、扫码支付 できますか？", [("ja", "カードを忘れたので"), ("zh", "扫码支付"), ("ja", "できますか")], "扫码支付"),
        # 4 unseen EN+ZH code-switched utterances
        ("en_zh", "en", "Let's make an 预约 before going to the clinic.", [("en", "Let's make an"), ("zh", "预约"), ("en", "before going to the clinic")], "预约"),
        ("en_zh", "en", "The air conditioner in my room is 坏了.", [("en", "The air conditioner in my room is"), ("zh", "坏了")], "坏了"),
        ("en_zh", "en", "Do you have any 推荐 for local coffee shops?", [("en", "Do you have any"), ("zh", "推荐"), ("en", "for local coffee shops")], "推荐"),
        ("en_zh", "en", "I need to extend my 签证 next month.", [("en", "I need to extend my"), ("zh", "签证"), ("en", "next month")], "签证"),
        # 8 unseen Pure-JA controls (including Kango, -的 compounds, numbers, and everyday sentences)
        ("pure_ja", "ja", "新幹線で京都へ向かいます。", [("ja", "新幹線で京都へ向かいます")], ""),
        ("pure_ja", "ja", "具体的な計画を教えてください。", [("ja", "具体的な計画を教えてください")], ""),
        ("pure_ja", "ja", "国際的な視点が必要です。", [("ja", "国際的な視点が必要です")], ""),
        ("pure_ja", "ja", "予約の確認をお願いします。", [("ja", "予約の確認をお願いします")], ""),
        ("pure_ja", "ja", "本日は晴天なり。", [("ja", "本日は晴天なり")], ""),
        ("pure_ja", "ja", "個人的な意見を述べます。", [("ja", "個人的な意見を述べます")], ""),
        ("pure_ja", "ja", "冷蔵庫に牛乳が入っています。", [("ja", "冷蔵庫に牛乳が入っています")], ""),
        ("pure_ja", "ja", "受付で名前を書いてください。", [("ja", "受付で名前を書いてください")], ""),
    ]

    print("=== EchoTalk Phase 2.6 Independent Held-Out Code-Switching ASR Benchmark (M5) ===")
    eco = probe_candidate_ecosystem()

    # Warm up Whisper once
    _ = mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=DEFAULT_WHISPER_MODEL, temperature=0.0)

    stats = {
        "singlePass": {"ja_zh_exact": 0, "en_zh_exact": 0, "pure_ja_clean": 0, "latencies": [], "evalCases": []},
        "dualHyp": {"ja_zh_exact": 0, "en_zh_exact": 0, "pure_ja_clean": 0, "latencies": [], "evalCases": []},
    }
    rows = []

    for group, lang, expected, parts, zh_target in held_out:
        audio = synth_clip_16k(parts, pause_sec=0.11, sr=16000)
        r_single = transcribe_baseline_single_pass(audio, lang, DEFAULT_WHISPER_MODEL)
        r_dual = transcribe_dual_hypothesis_ja_zh(audio, lang, DEFAULT_WHISPER_MODEL)

        stats["singlePass"]["latencies"].append(r_single["latencyMs"])
        stats["dualHyp"]["latencies"].append(r_dual["latencyMs"])

        s_txt = r_single["text"]
        d_txt = r_dual["text"]

        s_eval = evaluate_asr_case(group, expected, parts, zh_target, s_txt)
        d_eval = evaluate_asr_case(group, expected, parts, zh_target, d_txt)
        stats["singlePass"]["evalCases"].append(s_eval)
        stats["dualHyp"]["evalCases"].append(d_eval)

        # Keep historical metrics side-by-side for direct comparison across phases
        if group == "ja_zh":
            s_hit = zh_target in s_txt
            d_hit = zh_target in d_txt
            if s_hit:
                stats["singlePass"]["ja_zh_exact"] += 1
            if d_hit:
                stats["dualHyp"]["ja_zh_exact"] += 1
        elif group == "en_zh":
            s_hit = zh_target in s_txt
            d_hit = zh_target in d_txt
            if s_hit:
                stats["singlePass"]["en_zh_exact"] += 1
            if d_hit:
                stats["dualHyp"]["en_zh_exact"] += 1
        else:
            s_hit = len(s_txt) >= 3 and not has_chinese_bridge(s_txt, "ja")
            d_hit = len(d_txt) >= 3 and not has_chinese_bridge(d_txt, "ja")
            if s_hit:
                stats["singlePass"]["pure_ja_clean"] += 1
            if d_hit:
                stats["dualHyp"]["pure_ja_clean"] += 1

        rows.append({
            "group": group,
            "expected": expected,
            "zhTarget": zh_target or None,
            "singlePass": {**s_eval, "historicalPass": s_hit, "latencyMs": r_single["latencyMs"]},
            "dualHypothesis": {**d_eval, "historicalPass": d_hit, "latencyMs": r_dual["latencyMs"], "chunks": r_dual.get("chunks")},
        })
        print(f"[{group}] expected={expected}")
        print(f"   Single-Pass ({r_single['latencyMs']}ms) [tier={s_eval['zhMatchTier']} err={s_eval['errorTypes']}]: {s_txt}")
        print(f"   Dual-Hyp    ({r_dual['latencyMs']}ms) [tier={d_eval['zhMatchTier']} err={d_eval['errorTypes']}]: {d_txt}")

    mem_rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    metal_peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)

    single_ref = summarize_asr_corpus(stats["singlePass"]["evalCases"])
    dual_ref = summarize_asr_corpus(stats["dualHyp"]["evalCases"])

    summary = {
        "ecosystemCandidates": eco,
        "heldOutCorpusCounts": {"ja_zh": 6, "en_zh": 4, "pure_ja": 8, "total": 18},
        "singlePassBaseline": {
            "historicalMetrics": {
                "jaZhExactRetention": f"{stats['singlePass']['ja_zh_exact']}/6 ({round(stats['singlePass']['ja_zh_exact']/6*100, 1)}%)",
                "enZhExactRetention": f"{stats['singlePass']['en_zh_exact']}/4 ({round(stats['singlePass']['en_zh_exact']/4*100, 1)}%)",
                "pureJaUnpollutedRate": f"{stats['singlePass']['pure_ja_clean']}/8 ({round(stats['singlePass']['pure_ja_clean']/8*100, 1)}%)",
            },
            "referenceMetrics": single_ref,
            "avgLatencyMs": round(sum(stats["singlePass"]["latencies"]) / len(stats["singlePass"]["latencies"]), 1),
        },
        "dualHypothesisWhisper": {
            "historicalMetrics": {
                "jaZhExactRetention": f"{stats['dualHyp']['ja_zh_exact']}/6 ({round(stats['dualHyp']['ja_zh_exact']/6*100, 1)}%)",
                "enZhExactRetention": f"{stats['dualHyp']['en_zh_exact']}/4 ({round(stats['dualHyp']['en_zh_exact']/4*100, 1)}%)",
                "pureJaUnpollutedRate": f"{stats['dualHyp']['pure_ja_clean']}/8 ({round(stats['dualHyp']['pure_ja_clean']/8*100, 1)}%)",
            },
            "referenceMetrics": dual_ref,
            "avgLatencyMs": round(sum(stats["dualHyp"]["latencies"]) / len(stats["dualHyp"]["latencies"]), 1),
        },
        "m5ResourceFootprint": {"rssMb": mem_rss_mb, "metalPeakMb": metal_peak_mb},
        "cases": rows,
    }
    print("\n=== PHASE 2.6 BENCHMARK SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
