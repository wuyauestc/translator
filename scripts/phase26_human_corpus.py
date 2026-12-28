#!/usr/bin/env python3
"""
EchoTalk Phase 2.6 — Real-Microphone Human Code-Switching Corpus Recorder & Sequential Multi-ASR Benchmark

Modes:
  1. Record 30~50 natural human utterances via local WebAudio 16kHz unclipped WAV recorder (127.0.0.1:3895):
       local-engine/.venv/bin/python scripts/phase26_human_corpus.py --record

  2. Benchmark recorded human corpus sequentially (1 model resident at a time on 16GB unified memory):
       HF_HUB_OFFLINE=1 local-engine/.venv/bin/python scripts/phase26_human_corpus.py --eval

     Evaluates with `local-engine/asr_eval.py` (WER/CER + 3-tier Chinese match + P50/P95 latency + Metal/RSS):
       - Candidate 1: `mlx-community/whisper-large-v3-turbo` (mlx-whisper)
       - Candidate 2: `SenseVoice-Small` (funasr-onnx int8 or mlx-audio, when installed & cached)
       - Candidate 3: `Qwen3-ASR-0.6B` (qwen3-asr-mlx `mlx-community/Qwen3-ASR-0.6B-bf16`, when installed & cached)

All user voice WAVs are stored strictly in `local-engine/human_corpus/` (git-ignored, never uploaded).
"""

from __future__ import annotations

import argparse
import base64
import gc
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "local-engine"))

from asr_eval import evaluate_asr_case, summarize_asr_corpus  # noqa: E402
from server import DEFAULT_WHISPER_MODEL  # noqa: E402

CORPUS_DIR = ROOT / "local-engine" / "human_corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

# 36 natural, zero-prompt-overlap real-life code-switching & control prompts (16 JA+ZH, 12 EN+ZH, 8 Pure-JA)
DEFAULT_PROMPTS: list[dict[str, Any]] = [
    # --- 16 JA+ZH Natural Intra-Sentential Code-Switching ---
    {"id": "jz_01", "group": "ja_zh", "lang": "ja", "text": "すみません、この近くに 充电的地方 はありますか？", "zh": "充电的地方", "parts": [["ja", "すみません、この近くに"], ["zh", "充电的地方"], ["ja", "はありますか"]]},
    {"id": "jz_02", "group": "ja_zh", "lang": "ja", "text": "今日の電車、なんか 特别挤 ですね。", "zh": "特别挤", "parts": [["ja", "今日の電車、なんか"], ["zh", "特别挤"], ["ja", "ですね"]]},
    {"id": "jz_03", "group": "ja_zh", "lang": "ja", "text": "さっき言ったこと、ちょっと 忘词了、もう一回いいですか？", "zh": "忘词了", "parts": [["ja", "さっき言ったこと、ちょっと"], ["zh", "忘词了"], ["ja", "もう一回いいですか"]]},
    {"id": "jz_04", "group": "ja_zh", "lang": "ja", "text": "このアプリで 外卖 を頼むことはできますか？", "zh": "外卖", "parts": [["ja", "このアプリで"], ["zh", "外卖"], ["ja", "を頼むことはできますか"]]},
    {"id": "jz_05", "group": "ja_zh", "lang": "ja", "text": "エアコンの温度、少し 调低一点 してもいい？", "zh": "调低一点", "parts": [["ja", "エアコンの温度、少し"], ["zh", "调低一点"], ["ja", "してもいい"]]},
    {"id": "jz_06", "group": "ja_zh", "lang": "ja", "text": "明日の朝は 早起 しないといけないから、もう寝ます。", "zh": "早起", "parts": [["ja", "明日の朝は"], ["zh", "早起"], ["ja", "しないといけないから、もう寝ます"]]},
    {"id": "jz_07", "group": "ja_zh", "lang": "ja", "text": "この店のコーヒー、意外と 性价比很高 だよ。", "zh": "性价比很高", "parts": [["ja", "この店のコーヒー、意外と"], ["zh", "性价比很高"], ["ja", "だよ"]]},
    {"id": "jz_08", "group": "ja_zh", "lang": "ja", "text": "荷物が重すぎて、ロッカーに 寄存 したいです。", "zh": "寄存", "parts": [["ja", "荷物が重すぎて、ロッカーに"], ["zh", "寄存"], ["ja", "したいです"]]},
    {"id": "jz_09", "group": "ja_zh", "lang": "ja", "text": "最近仕事が忙しくて、ずっと 加班 しています。", "zh": "加班", "parts": [["ja", "最近仕事が忙しくて、ずっと"], ["zh", "加班"], ["ja", "しています"]]},
    {"id": "jz_10", "group": "ja_zh", "lang": "ja", "text": "すみません、レシートと 发票 をもらえますか？", "zh": "发票", "parts": [["ja", "すみません、レシートと"], ["zh", "发票"], ["ja", "をもらえますか"]]},
    {"id": "jz_11", "group": "ja_zh", "lang": "ja", "text": "日本のゴミ分別、最初は本当に 搞不清楚 でした。", "zh": "搞不清楚", "parts": [["ja", "日本のゴミ分別、最初は本当に"], ["zh", "搞不清楚"], ["ja", "でした"]]},
    {"id": "jz_12", "group": "ja_zh", "lang": "ja", "text": "ネットが遅くて、画面がずっと 卡住了。", "zh": "卡住了", "parts": [["ja", "ネットが遅くて、画面がずっと"], ["zh", "卡住了"]]},
    {"id": "jz_13", "group": "ja_zh", "lang": "ja", "text": "花粉の季節になると、毎日 过敏 でつらいです。", "zh": "过敏", "parts": [["ja", "花粉の季節になると、毎日"], ["zh", "过敏"], ["ja", "でつらいです"]]},
    {"id": "jz_14", "group": "ja_zh", "lang": "ja", "text": "このシャツ、別のサイズに 换一下 できますか？", "zh": "换一下", "parts": [["ja", "このシャツ、別のサイズに"], ["zh", "换一下"], ["ja", "できますか"]]},
    {"id": "jz_15", "group": "ja_zh", "lang": "ja", "text": "週末は家で 躺平 して映画を見たいです。", "zh": "躺平", "parts": [["ja", "週末は家で"], ["zh", "躺平"], ["ja", "して映画を見たいです"]]},
    {"id": "jz_16", "group": "ja_zh", "lang": "ja", "text": "予約なしで入るのは、たぶん 不太可能 だと思います。", "zh": "不太可能", "parts": [["ja", "予約なしで入るのは、たぶん"], ["zh", "不太可能"], ["ja", "だと思います"]]},
    # --- 12 EN+ZH Natural Intra-Sentential Code-Switching ---
    {"id": "ez_01", "group": "en_zh", "lang": "en", "text": "Sorry I'm late, there was a huge 堵车 on the bridge.", "zh": "堵车", "parts": [["en", "Sorry I'm late, there was a huge"], ["zh", "堵车"], ["en", "on the bridge"]]},
    {"id": "ez_02", "group": "en_zh", "lang": "en", "text": "Can I get this dish without 香菜, please?", "zh": "香菜", "parts": [["en", "Can I get this dish without"], ["zh", "香菜"], ["en", "please"]]},
    {"id": "ez_03", "group": "en_zh", "lang": "en", "text": "I need to 报销 these hotel receipts after the trip.", "zh": "报销", "parts": [["en", "I need to"], ["zh", "报销"], ["en", "these hotel receipts after the trip"]]},
    {"id": "ez_04", "group": "en_zh", "lang": "en", "text": "My laptop battery is 没电了, do you have a charger?", "zh": "没电了", "parts": [["en", "My laptop battery is"], ["zh", "没电了"], ["en", "do you have a charger"]]},
    {"id": "ez_05", "group": "en_zh", "lang": "en", "text": "The landlord asked for two months of 押金 upfront.", "zh": "押金", "parts": [["en", "The landlord asked for two months of"], ["zh", "押金"], ["en", "upfront"]]},
    {"id": "ez_06", "group": "en_zh", "lang": "en", "text": "Let's AA制 for dinner tonight so it's simple.", "zh": "AA制", "parts": [["en", "Let's"], ["zh", "AA制"], ["en", "for dinner tonight so it's simple"]]},
    {"id": "ez_07", "group": "en_zh", "lang": "en", "text": "I haven't 倒时差 yet, so I woke up at four in the morning.", "zh": "倒时差", "parts": [["en", "I haven't"], ["zh", "倒时差"], ["en", "yet, so I woke up at four in the morning"]]},
    {"id": "ez_08", "group": "en_zh", "lang": "en", "text": "Is there a 保修期 if this headphones cable breaks?", "zh": "保修期", "parts": [["en", "Is there a"], ["zh", "保修期"], ["en", "if this headphones cable breaks"]]},
    {"id": "ez_09", "group": "en_zh", "lang": "en", "text": "His explanation was kind of 敷衍, to be honest.", "zh": "敷衍", "parts": [["en", "His explanation was kind of"], ["zh", "敷衍"], ["en", "to be honest"]]},
    {"id": "ez_10", "group": "en_zh", "lang": "en", "text": "Could we 改期 our meeting to Thursday afternoon?", "zh": "改期", "parts": [["en", "Could we"], ["zh", "改期"], ["en", "our meeting to Thursday afternoon"]]},
    {"id": "ez_11", "group": "en_zh", "lang": "en", "text": "This neighborhood feels very 有烟火气 at night.", "zh": "有烟火气", "parts": [["en", "This neighborhood feels very"], ["zh", "有烟火气"], ["en", "at night"]]},
    {"id": "ez_12", "group": "en_zh", "lang": "en", "text": "I accidentally 剧透了 the ending of the movie to my friend.", "zh": "剧透了", "parts": [["en", "I accidentally"], ["zh", "剧透了"], ["en", "the ending of the movie to my friend"]]},
    # --- 8 Pure Japanese Controls (Kango, long vowels, geminates, particles) ---
    {"id": "pj_01", "group": "pure_ja", "lang": "ja", "text": "明日の会議の資料を準備しておきます。", "zh": "", "parts": [["ja", "明日の会議の資料を準備しておきます"]]},
    {"id": "pj_02", "group": "pure_ja", "lang": "ja", "text": "駅前の切符売り場で新幹線の指定席を買った。", "zh": "", "parts": [["ja", "駅前の切符売り場で新幹線の指定席を買った"]]},
    {"id": "pj_03", "group": "pure_ja", "lang": "ja", "text": "基本的な動作は問題なく確認できました。", "zh": "", "parts": [["ja", "基本的な動作は問題なく確認できました"]]},
    {"id": "pj_04", "group": "pure_ja", "lang": "ja", "text": "おばあさんは毎朝公園を散歩しています。", "zh": "", "parts": [["ja", "おばあさんは毎朝公園を散歩しています"]]},
    {"id": "pj_05", "group": "pure_ja", "lang": "ja", "text": "クレジットカードで一括払いお願いします。", "zh": "", "parts": [["ja", "クレジットカードで一括払いお願いします"]]},
    {"id": "pj_06", "group": "pure_ja", "lang": "ja", "text": "天気が良ければ、週末に京都へ出かけたいです。", "zh": "", "parts": [["ja", "天気が良ければ、週末に京都へ出かけたいです"]]},
    {"id": "pj_07", "group": "pure_ja", "lang": "ja", "text": "ご不明な点がございましたら、遠慮なくお知らせください。", "zh": "", "parts": [["ja", "ご不明な点がございましたら、遠慮なくお知らせください"]]},
    {"id": "pj_08", "group": "pure_ja", "lang": "ja", "text": "図書館で借りた雑誌を来週までに返却します。", "zh": "", "parts": [["ja", "図書館で借りた雑誌を来週までに返却します"]]},
]


def load_manifest() -> dict[str, Any]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    init = {"createdAt": int(time.time() * 1000), "prompts": DEFAULT_PROMPTS, "recordings": {}}
    MANIFEST_PATH.write_text(json.dumps(init, ensure_ascii=False, indent=2), encoding="utf-8")
    return init


def save_manifest(data: dict[str, Any]) -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def evaluate_recordings_sequential() -> dict[str, Any]:
    """Run installed ASR candidates ONE BY ONE (freeing RAM/Metal cache between models) on recorded human WAVs."""
    import mlx.core as mx
    import mlx_whisper

    manifest = load_manifest()
    recs = manifest.get("recordings", {})
    prompts_by_id = {p["id"]: p for p in manifest.get("prompts", DEFAULT_PROMPTS)}

    valid_items = []
    for pid, meta in recs.items():
        wav_file = CORPUS_DIR / meta["wavFile"]
        if wav_file.exists() and pid in prompts_by_id:
            valid_items.append((prompts_by_id[pid], meta, wav_file))

    if not valid_items:
        return {"ok": False, "error": f"No human WAV recordings found in {CORPUS_DIR}. Run with --record first."}

    proc = psutil.Process(os.getpid())
    results_by_model: dict[str, Any] = {}

    # --- Model 1: Whisper large-v3-turbo (Single-Pass Baseline) ---
    mx.reset_peak_memory()
    _ = mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=DEFAULT_WHISPER_MODEL, temperature=0.0)
    w_cases, w_lats = [], []
    for prm, meta, wav_path in valid_items:
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio[:, 0]
        lang = prm["lang"]
        init_prompt = (
            "こんにちは、今天は日本語と中文で話します。"
            if lang == "ja"
            else "Hello, 今天 we speak English mixed with 中文."
        )
        t0 = time.perf_counter()
        out = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=DEFAULT_WHISPER_MODEL,
            initial_prompt=init_prompt,
            condition_on_previous_text=False,
            temperature=0.0,
        )
        lat_ms = round((time.perf_counter() - t0) * 1000, 1)
        w_lats.append(lat_ms)
        txt = (out.get("text") or "").strip()
        ev = evaluate_asr_case(
            prm["group"],
            meta.get("actualText") or prm["text"],
            [(a, b) for a, b in (meta.get("parts") or prm["parts"])],
            meta.get("zh") if meta.get("zh") is not None else prm["zh"],
            txt,
        )
        ev["latencyMs"] = lat_ms
        ev["id"] = prm["id"]
        w_cases.append(ev)

    results_by_model["whisper-large-v3-turbo"] = {
        "status": "BENCHMARKED_ON_HUMAN_CORPUS",
        "count": len(w_cases),
        "latencyMs": {"avg": round(statistics.mean(w_lats), 1), "p50": percentile(w_lats, 50), "p95": percentile(w_lats, 95)},
        "memoryMb": {"rssMb": round(proc.memory_info().rss / (1024 * 1024), 1), "metalPeakMb": round(mx.get_peak_memory() / (1024 * 1024), 1)},
        "metrics": summarize_asr_corpus(w_cases),
        "cases": w_cases,
    }
    mx.clear_cache()
    gc.collect()

    # --- Model 2: SenseVoice-Small (runs automatically if funasr_onnx or mlx_audio is installed & cached) ---
    if importlib.util.find_spec("funasr_onnx"):
        try:
            from funasr_onnx import SenseVoiceSmall
            mx.reset_peak_memory()
            sv_dir = os.environ.get("ECHOTALK_SENSEVOICE_DIR", "iic/SenseVoiceSmall")
            sv_model = SenseVoiceSmall(sv_dir, batch_size=1, quantize=True)
            sv_cases, sv_lats = [], []
            import re as _re
            for prm, meta, wav_path in valid_items:
                t0 = time.perf_counter()
                res = sv_model([str(wav_path)], language="auto", use_itn=True)
                lat_ms = round((time.perf_counter() - t0) * 1000, 1)
                sv_lats.append(lat_ms)
                raw_sv = res[0] if isinstance(res, list) and res else str(res)
                clean_sv = _re.sub(r"<\|[^|>]+\|>", "", raw_sv).strip()
                ev = evaluate_asr_case(
                    prm["group"],
                    meta.get("actualText") or prm["text"],
                    [(a, b) for a, b in (meta.get("parts") or prm["parts"])],
                    meta.get("zh") if meta.get("zh") is not None else prm["zh"],
                    clean_sv,
                )
                ev["latencyMs"] = lat_ms
                ev["id"] = prm["id"]
                sv_cases.append(ev)
            results_by_model["SenseVoice-Small-int8"] = {
                "status": "BENCHMARKED_ON_HUMAN_CORPUS",
                "count": len(sv_cases),
                "latencyMs": {"avg": round(statistics.mean(sv_lats), 1), "p50": percentile(sv_lats, 50), "p95": percentile(sv_lats, 95)},
                "memoryMb": {"rssMb": round(proc.memory_info().rss / (1024 * 1024), 1)},
                "metrics": summarize_asr_corpus(sv_cases),
                "cases": sv_cases,
            }
            del sv_model
            gc.collect()
        except Exception as exc:
            results_by_model["SenseVoice-Small-int8"] = {"status": "NOT_BENCHMARKED", "reason": str(exc)}
    else:
        results_by_model["SenseVoice-Small-int8"] = {
            "status": "NOT_BENCHMARKED",
            "reason": "funasr-onnx package / weights not installed yet",
        }

    # --- Model 3: Qwen3-ASR-0.6B (runs automatically if qwen3_asr_mlx is installed & cached) ---
    if importlib.util.find_spec("qwen3_asr_mlx"):
        try:
            import qwen3_asr_mlx as qasr
            mx.reset_peak_memory()
            repo = os.environ.get("ECHOTALK_QWEN_ASR_MODEL", "mlx-community/Qwen3-ASR-0.6B-bf16")
            loader = getattr(qasr, "load_model", None) or getattr(qasr, "Qwen3ASR", None)
            if loader is None:
                raise RuntimeError("qwen3_asr_mlx entry point not found")
            q_model = loader(repo)
            q_cases, q_lats = [], []
            for prm, meta, wav_path in valid_items:
                t0 = time.perf_counter()
                if hasattr(q_model, "transcribe"):
                    q_out = q_model.transcribe(str(wav_path))
                else:
                    q_out = qasr.transcribe(q_model, str(wav_path))
                lat_ms = round((time.perf_counter() - t0) * 1000, 1)
                q_lats.append(lat_ms)
                txt = q_out.get("text", "").strip() if isinstance(q_out, dict) else str(q_out).strip()
                ev = evaluate_asr_case(
                    prm["group"],
                    meta.get("actualText") or prm["text"],
                    [(a, b) for a, b in (meta.get("parts") or prm["parts"])],
                    meta.get("zh") if meta.get("zh") is not None else prm["zh"],
                    txt,
                )
                ev["latencyMs"] = lat_ms
                ev["id"] = prm["id"]
                q_cases.append(ev)
            results_by_model["Qwen3-ASR-0.6B"] = {
                "status": "BENCHMARKED_ON_HUMAN_CORPUS",
                "count": len(q_cases),
                "latencyMs": {"avg": round(statistics.mean(q_lats), 1), "p50": percentile(q_lats, 50), "p95": percentile(q_lats, 95)},
                "memoryMb": {"rssMb": round(proc.memory_info().rss / (1024 * 1024), 1), "metalPeakMb": round(mx.get_peak_memory() / (1024 * 1024), 1)},
                "metrics": summarize_asr_corpus(q_cases),
                "cases": q_cases,
            }
            del q_model
            mx.clear_cache()
            gc.collect()
        except Exception as exc:
            results_by_model["Qwen3-ASR-0.6B"] = {"status": "NOT_BENCHMARKED", "reason": str(exc)}
    else:
        results_by_model["Qwen3-ASR-0.6B"] = {
            "status": "NOT_BENCHMARKED",
            "reason": "qwen3-asr-mlx package / weights not installed yet",
        }

    report = {"ok": True, "recordedClips": len(valid_items), "models": results_by_model}
    out_path = CORPUS_DIR / "latest_eval_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


RECORDER_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>EchoTalk Phase 2.6 真人自然混说语料采集器</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background:#0f172a; color:#f8fafc; max-width:860px; margin:28px auto; padding:0 18px; }
  .card { background:#1e293b; border:1px solid #334155; border-radius:14px; padding:20px; margin-bottom:16px; }
  .tag { display:inline-block; padding:3px 9px; border-radius:99px; font-size:12px; font-weight:700; background:#334155; }
  .tag.ja_zh { background:#7c3aed; } .tag.en_zh { background:#0284c7; } .tag.pure_ja { background:#059669; }
  .prompt-text { font-size:23px; font-weight:800; margin:14px 0; line-height:1.45; }
  button { cursor:pointer; border:none; border-radius:10px; padding:10px 16px; font-size:14px; font-weight:700; background:#334155; color:#fff; }
  button.primary { background:#2563eb; } button.rec { background:#dc2626; } button.good { background:#059669; }
  input { width:100%; box-sizing:border-box; padding:9px 12px; border-radius:8px; border:1px solid #475569; background:#0f172a; color:#f8fafc; font-size:15px; margin-top:6px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(74px, 1fr)); gap:6px; }
  .slot { padding:7px 4px; text-align:center; border-radius:8px; font-size:12px; background:#0f172a; border:1px solid #334155; cursor:pointer; }
  .slot.done { border-color:#10b981; color:#34d399; } .slot.cur { background:#2563eb; color:#fff; }
</style>
</head>
<body>
  <h2>🎙 EchoTalk Phase 2.6 真人混说录音采集（16kHz 无增益原始测量 WAV）</h2>
  <p style="color:#94a3b8;font-size:13.5px;">按 <strong>空格键</strong> 开始/结束录音（自然口语即可，如果实际说的时候词序微调了，可直接在下方文本框改一下实际说出的文字）。所有录音仅保存在本机 <code>local-engine/human_corpus/</code>（已加入 .gitignore，绝不上传）。</p>
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <div><span id="p-tag" class="tag"></span> <strong id="p-idx" style="margin-left:8px;"></strong></div>
      <div id="p-progress" style="color:#34d399;font-weight:700;"></div>
    </div>
    <div class="prompt-text" id="p-text"></div>
    <label style="font-size:12.5px;color:#94a3b8;">若自然开口时增删了语气词，可微调实际说出的参考句：</label>
    <input id="p-actual" type="text">
    <div style="display:flex;gap:10px;align-items:center;margin-top:16px;flex-wrap:wrap;">
      <button id="btn-rec" class="primary">🎙 点击录音（或按空格）</button>
      <button id="btn-play" disabled>▶ 回放本条</button>
      <button id="btn-prev">← 上一条</button>
      <button id="btn-next">下一条 →</button>
      <span id="rec-status" style="color:#94a3b8;font-size:13px;"></span>
    </div>
  </div>
  <div class="card">
    <div style="font-size:13px;color:#94a3b8;margin-bottom:8px;">题库列表（绿框 = 已录制）：</div>
    <div class="grid" id="slot-grid"></div>
  </div>
<script>
let state = { prompts: [], recordings: {} }, idx = 0, recording = false, audioCtx = null, stream = null, proc = null, chunks = [];
const $ = (id) => document.getElementById(id);

function encodeWav16k(floatChunks, inRate) {
  const ratio = inRate / 16000;
  let flatLen = 0; for (const c of floatChunks) flatLen += c.length;
  const flat = new Float32Array(flatLen);
  let off = 0; for (const c of floatChunks) { flat.set(c, off); off += c.length; }
  const outLen = Math.floor(flat.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio, i0 = Math.floor(pos), frac = pos - i0;
    const s = flat[i0] + (flat[Math.min(flat.length - 1, i0 + 1)] - flat[i0]) * frac;
    pcm[i] = Math.max(-32768, Math.min(32767, Math.round(s * 32767)));
  }
  const buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  ws(0,'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); ws(8,'WAVE'); ws(12,'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  ws(36,'data'); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, pcm[i], true);
  return { blob: new Blob([buf], { type: 'audio/wav' }), dur: pcm.length / 16000 };
}

function render() {
  const p = state.prompts[idx]; if (!p) return;
  const rec = state.recordings[p.id];
  $('p-tag').textContent = p.group.toUpperCase(); $('p-tag').className = 'tag ' + p.group;
  $('p-idx').textContent = `${idx + 1} / ${state.prompts.length} (${p.id})`;
  $('p-progress').textContent = `已录 ${Object.keys(state.recordings).length} / ${state.prompts.length} 条`;
  $('p-text').textContent = p.text;
  $('p-actual').value = rec?.actualText || p.text;
  $('btn-play').disabled = !rec;
  $('rec-status').textContent = rec ? `✅ 已保存 (${rec.durationSec}s)` : '尚未录制';
  $('slot-grid').innerHTML = state.prompts.map((x, i) =>
    `<div class="slot ${state.recordings[x.id] ? 'done' : ''} ${i === idx ? 'cur' : ''}" onclick="jump(${i})">${x.id}</div>`
  ).join('');
}
window.jump = (i) => { if (!recording) { idx = i; render(); } };

async function toggleRec() {
  if (!recording) {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } });
    audioCtx = new AudioContext(); chunks = [];
    const src = audioCtx.createMediaStreamSource(stream);
    proc = audioCtx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (e) => { if (recording) chunks.push(new Float32Array(e.inputBuffer.getChannelData(0))); };
    const mute = audioCtx.createGain(); mute.gain.value = 0;
    src.connect(proc); proc.connect(mute); mute.connect(audioCtx.destination);
    recording = true;
    $('btn-rec').textContent = '⏹ 结束并保存（空格）'; $('btn-rec').className = 'rec';
    $('rec-status').textContent = '🔴 正在录制原始无损单声道…';
    return;
  }
  recording = false;
  const sr = audioCtx.sampleRate;
  proc.disconnect(); stream.getTracks().forEach(t => t.stop()); await audioCtx.close();
  $('btn-rec').textContent = '🎙 点击录音（或按空格）'; $('btn-rec').className = 'primary';
  const wav = encodeWav16k(chunks, sr);
  if (wav.dur < 0.35) { $('rec-status').textContent = '⚠ 录音太短，未保存'; return; }
  const b64 = await new Promise((res) => { const r = new FileReader(); r.onload = () => res(r.result.split(',')[1]); r.readAsDataURL(wav.blob); });
  const p = state.prompts[idx];
  const resp = await (await fetch('/api/save', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ id: p.id, actualText: $('p-actual').value.trim(), wavBase64: b64, durationSec: Number(wav.dur.toFixed(2)) }) })).json();
  state = resp.manifest;
  if (idx < state.prompts.length - 1) idx++;
  render();
}

$('btn-rec').onclick = toggleRec;
$('btn-prev').onclick = () => { if (!recording && idx > 0) { idx--; render(); } };
$('btn-next').onclick = () => { if (!recording && idx < state.prompts.length - 1) { idx++; render(); } };
$('btn-play').onclick = () => { const p = state.prompts[idx]; if (state.recordings[p.id]) new Audio(`/api/wav/${p.id}?t=${Date.now()}`).play(); };
document.addEventListener('keydown', (e) => { if (e.code === 'Space' && document.activeElement.tagName !== 'INPUT') { e.preventDefault(); toggleRec(); } });
fetch('/api/manifest').then(r => r.json()).then(d => { state = d; render(); });
</script>
</body>
</html>
"""


def run_recorder_server(port: int) -> None:
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, HTMLResponse
    from pydantic import BaseModel

    app = FastAPI()

    class SaveReq(BaseModel):
        id: str
        actualText: str
        wavBase64: str
        durationSec: float

    @app.get("/", response_class=HTMLResponse)
    def index():
        return RECORDER_HTML

    @app.get("/api/manifest")
    def get_manifest():
        return load_manifest()

    @app.get("/api/wav/{pid}")
    def get_wav(pid: str):
        m = load_manifest()
        rec = m.get("recordings", {}).get(pid)
        if not rec:
            return HTMLResponse("not found", status_code=404)
        return FileResponse(CORPUS_DIR / rec["wavFile"], media_type="audio/wav")

    @app.post("/api/save")
    def save_clip(req: SaveReq):
        m = load_manifest()
        fname = f"{req.id}.wav"
        (CORPUS_DIR / fname).write_bytes(base64.b64decode(req.wavBase64))
        m.setdefault("recordings", {})[req.id] = {
            "wavFile": fname,
            "actualText": req.actualText,
            "durationSec": req.durationSec,
            "recordedAt": int(time.time() * 1000),
        }
        save_manifest(m)
        return {"ok": True, "manifest": m}

    print(f"🎙 Phase 2.6 Human Corpus Recorder listening at http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def main() -> int:
    parser = argparse.ArgumentParser(description="EchoTalk Phase 2.6 Human Corpus Recorder & Multi-ASR Evaluator")
    parser.add_argument("--record", action="store_true", help="Start local WebAudio 16kHz recorder on 127.0.0.1")
    parser.add_argument("--eval", action="store_true", help="Run sequential multi-ASR benchmark on recorded human corpus")
    parser.add_argument("--port", type=int, default=3895, help="Local port for --record UI (default: 3895)")
    args = parser.parse_args()

    if args.eval:
        rep = evaluate_recordings_sequential()
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep.get("ok") else 1

    run_recorder_server(args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
