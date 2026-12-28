"""
EchoTalk Local Offline Engine (Phase 2.5) for Apple Silicon (M-series / 16GB Unified Memory)
- STT: mlx-whisper (whisper-large-v3-turbo) with neutral domain-free prompt & clause-level code-switch detection
- LLM: mlx-lm (Qwen3-4B-4bit / Qwen3-8B-4bit) with TRUE tokenizer-measured 4096-token budget & enable_thinking=False
- Streaming TTS: Dynamic EN/JA clause splitter + Kokoro-82M ONNX (honest X-Local-TTS-Backend header on fallback)
- Acoustic Engine: Praat (parselmouth) directional relative-semitone F0 contour + independent duration + SNR/clipping
- Memory State Scheduler: Serial Metal GPU lock + mx.clear_cache() + RSS/Metal telemetry + T1..T5 live metrics
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from contextlib import contextmanager
import gc
import io
import json
import os
import re
import threading
import time
from typing import Any

import mlx.core as mx
import numpy as np
import psutil
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from acoustic import analyze_acoustic_pair, decode_base64_audio
from hybrid_asr import HybridASRClient, check_hybrid_readiness, is_hybrid_available, is_hybrid_requested
from tts_engine import LocalTTSEngine

app = FastAPI(title="EchoTalk Local Offline Engine", version="2.6")

DEFAULT_LLM_MODEL = os.environ.get("ECHOTALK_LLM_MODEL", "mlx-community/Qwen3-4B-4bit")
DEFAULT_FALLBACK_WHISPER = "mlx-community/whisper-large-v3-turbo"
DEFAULT_WHISPER_MODEL = os.environ.get("ECHOTALK_WHISPER_MODEL", "hybrid-phase26")
MAX_CONTEXT_TOKENS = 4096

tts_engine = LocalTTSEngine()


def _clear_mlx_cache() -> None:
    try:
        mx.clear_cache()
    except Exception:
        try:
            mx.metal.clear_cache()
        except Exception:
            pass


def _memory_snapshot() -> dict[str, Any]:
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    active_mb = 0.0
    peak_mb = 0.0
    try:
        active_mb = round(mx.get_active_memory() / (1024 * 1024), 1)
        peak_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)
    except Exception:
        try:
            active_mb = round(mx.metal.get_active_memory() / (1024 * 1024), 1)
            peak_mb = round(mx.metal.get_peak_memory() / (1024 * 1024), 1)
        except Exception:
            pass
    return {"rssMb": rss_mb, "metalActiveMb": active_mb, "metalPeakMb": peak_mb}


# ---------- True 4096-Token Context Budget Enforcement ----------

def count_prompt_tokens(tokenizer, messages: list[dict[str, str]], enable_thinking: bool = False) -> int:
    """Measure exact token count using the real LLM tokenizer (NOT message count)."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            toks = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            return len(toks)
        except TypeError:
            try:
                toks = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
                return len(toks)
            except Exception:
                pass
        except Exception:
            pass
    # Fallback to tokenizer.encode on concatenated messages
    joined = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
    return len(tokenizer.encode(joined))


def _truncate_text_to_tokens(tokenizer, text: str, max_tokens: int) -> str:
    """
    Head + Tail smart truncation: preserves the task/persona header (top 25%) AND the
    most recent turns + trailing JSON schema instructions (bottom 75%), omitting the oldest middle!
    """
    if max_tokens <= 8:
        return ""
    ids = tokenizer.encode(text)
    if len(ids) <= max_tokens:
        return text
    sep = "\n...[earlier context omitted to fit 4096-token budget]...\n"
    sep_ids = tokenizer.encode(sep)
    avail = max(8, max_tokens - len(sep_ids))
    head_len = max(4, int(avail * 0.25))
    tail_len = max(4, avail - head_len)
    if hasattr(tokenizer, "decode"):
        combined = list(ids[:head_len]) + list(sep_ids) + list(ids[-tail_len:])
        return tokenizer.decode(combined[:max_tokens])
    ratio = avail / max(1, len(ids))
    keep_chars = max(16, int(len(text) * ratio))
    h_chars = max(4, int(keep_chars * 0.25))
    t_chars = max(4, keep_chars - h_chars)
    return text[:h_chars] + sep + text[-t_chars:]


def trim_messages_to_token_budget(
    tokenizer,
    system_prompt: str,
    history: list[dict[str, str]],
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
    reserve_gen_tokens: int = 260,
    enable_thinking: bool = False,
) -> tuple[list[dict[str, str]], int]:
    """
    Guarantee total prompt tokens <= (max_context_tokens - reserve_gen_tokens)
    using the real tokenizer. Preserves system prompt + newest turns (always keeping latest user turn).
    """
    budget = max(256, max_context_tokens - max(64, reserve_gen_tokens))
    sys_text = system_prompt or ""
    sys_msg = {"role": "system", "content": sys_text}

    # Cap system prompt to at most 55% of total prompt budget so user turns always fit
    max_sys_toks = int(budget * 0.55)
    if count_prompt_tokens(tokenizer, [sys_msg], enable_thinking) > max_sys_toks:
        sys_text = _truncate_text_to_tokens(tokenizer, sys_text, max_sys_toks - 16)
        sys_msg = {"role": "system", "content": sys_text}

    kept_rev: list[dict[str, str]] = []
    for idx in range(len(history) - 1, -1, -1):
        msg = history[idx]
        candidate = [sys_msg, *reversed(kept_rev), msg]
        tok_len = count_prompt_tokens(tokenizer, candidate, enable_thinking)
        if tok_len <= budget:
            kept_rev.append(msg)
        else:
            # Always keep the latest message even if it alone is huge by trimming it to fit
            if not kept_rev:
                base_toks = count_prompt_tokens(tokenizer, [sys_msg], enable_thinking)
                rem = max(32, budget - base_toks - 24)
                trimmed_content = _truncate_text_to_tokens(tokenizer, msg.get("content", ""), rem)
                kept_rev.append({"role": msg.get("role", "user"), "content": trimmed_content})
            break

    final_msgs = [sys_msg, *reversed(kept_rev)]
    final_toks = count_prompt_tokens(tokenizer, final_msgs, enable_thinking)
    return final_msgs, final_toks


class ModelHub:
    """Thread-safe lazy loader & memory-state scheduler for 16GB Unified Memory."""

    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.state = "idle"
        self.llm_name = ""
        self.llm_model = None
        self.llm_tokenizer = None
        self.whisper_name = DEFAULT_WHISPER_MODEL
        self.hybrid_asr = HybridASRClient()
        self.last_asr_backend = (
            "hybrid-phase26 (SenseVoice-int8 + Qwen3-ASR-0.6B)"
            if is_hybrid_available()
            else DEFAULT_FALLBACK_WHISPER
        )
        self.last_asr_fallback_reason = ""
        self._live_asr_lock = threading.Lock()
        self._live_turn_asr: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._live_urgent_lock = threading.Lock()
        self._live_urgent_count = 0

    @contextmanager
    def live_priority(self):
        with self._live_urgent_lock:
            self._live_urgent_count += 1
        try:
            yield
        finally:
            with self._live_urgent_lock:
                self._live_urgent_count = max(0, self._live_urgent_count - 1)

    def has_live_priority_waiter(self) -> bool:
        return self._live_urgent_count > 0

    def remember_live_turn_asr(self, turn_id: str, asr_result: dict[str, Any]) -> None:
        if not turn_id:
            return
        with self._live_asr_lock:
            self._live_turn_asr[turn_id] = dict(asr_result)
            self._live_turn_asr.move_to_end(turn_id)
            while len(self._live_turn_asr) > 24:
                self._live_turn_asr.popitem(last=False)

    def get_live_turn_asr(self, turn_id: str) -> dict[str, Any] | None:
        if not turn_id:
            return None
        with self._live_asr_lock:
            item = self._live_turn_asr.get(turn_id)
            return dict(item) if item is not None else None

    def ensure_llm(self, model_name: str):
        target = (model_name or DEFAULT_LLM_MODEL).strip()
        if self.llm_model is not None and self.llm_name == target:
            return self.llm_model, self.llm_tokenizer
        from mlx_lm import load

        if self.llm_model is not None:
            self.llm_model = None
            self.llm_tokenizer = None
            gc.collect()
            _clear_mlx_cache()

        print(f"[local-engine] loading MLX LLM: {target}")
        model, tokenizer = load(target)
        self.llm_model = model
        self.llm_tokenizer = tokenizer
        self.llm_name = target
        return model, tokenizer

    def format_prompt(self, tokenizer, messages: list[dict[str, str]], enable_thinking: bool = False) -> str:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def transcribe_pcm16_or_wav(self, wav_bytes: bytes, target_lang: str, whisper_model: str = "") -> dict[str, Any]:
        from scipy.signal import resample_poly

        w_model = (whisper_model or self.whisper_name or DEFAULT_WHISPER_MODEL).strip()
        self.whisper_name = w_model

        # Decode WAV directly in memory -> 16kHz mono float32 numpy array (ZERO ffmpeg subprocess!)
        audio_np, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)
        if sr != 16000 and len(audio_np) > 0:
            from math import gcd
            g = gcd(int(sr), 16000)
            audio_np = resample_poly(audio_np, 16000 // g, int(sr) // g).astype(np.float32)
        audio_np = np.ascontiguousarray(audio_np, dtype=np.float32)

        t0 = time.time()
        total_dur_sec = round(len(audio_np) / 16000.0, 2)
        want_hybrid = is_hybrid_requested(w_model)
        fallback_reason = ""
        h_res: dict[str, Any] | None = None
        raw_segs: list[dict[str, Any]] = []

        if want_hybrid:
            if is_hybrid_available():
                try:
                    with self.gpu_lock:
                        self.state = "asr"
                        h_res = self.hybrid_asr.transcribe_16k(audio_np, target_lang)
                except Exception as exc:
                    fallback_reason = f"hybrid_worker_error: {exc}"
                    self.hybrid_asr.shutdown()
                    h_res = None
                finally:
                    self.state = "idle"
            else:
                _, reason_detail = check_hybrid_readiness()
                fallback_reason = f"hybrid_unavailable: {reason_detail}"

        if h_res is not None:
            text = (h_res.get("text") or "").strip()
            detected_lang = h_res.get("detectedLang") or h_res.get("mixedDetected") or target_lang or "en"
            used_backend = f"hybrid-phase26:{h_res.get('route', 'auto')}"
            self.last_asr_fallback_reason = ""
        else:
            import mlx_whisper

            # Release warm hybrid worker RAM if switching to Whisper or recovering from failure (NEVER fall back to cloud!)
            self.hybrid_asr.shutdown()
            w_repo = DEFAULT_FALLBACK_WHISPER if want_hybrid else w_model
            if target_lang == "ja":
                init_prompt = "こんにちは、今天は日本語と中文で話します。"
            else:
                init_prompt = "Hello, 今天 we speak English mixed with 中文."
            try:
                with self.gpu_lock:
                    self.state = "asr"
                    result = mlx_whisper.transcribe(
                        audio_np,
                        path_or_hf_repo=w_repo,
                        initial_prompt=init_prompt,
                        condition_on_previous_text=False,
                        temperature=0.0,
                    )
                    _clear_mlx_cache()
            finally:
                self.state = "idle"
            text = (result.get("text") or "").strip()
            if text in (init_prompt, "Hello, 今天 we speak English mixed with 中文.", "こんにちは、今天は日本語と中文で話します。"):
                text = ""
            elif text.startswith("Hello, 今天 we speak English mixed with") or text.startswith("こんにちは、今天は日本語と中文で話します"):
                text = ""
            raw_segs = result.get("segments") or []
            detected_lang = result.get("language") or target_lang or "en"
            used_backend = f"whisper-fallback:{w_repo}" if fallback_reason else f"whisper:{w_repo}"
            self.last_asr_fallback_reason = fallback_reason

        self.last_asr_backend = used_backend

        segs_out: list[dict[str, Any]] = []
        has_zh = False

        if h_res is not None and isinstance(h_res.get("segments"), list) and len(h_res["segments"]) > 0:
            # P0-3: Directly preserve worker's structured CTC spans, provenance, & non-scorable flags!
            for seg in h_res["segments"]:
                sp = dict(seg)
                if sp.get("source") == "sensevoice_ja_ctc" and has_chinese_bridge(sp.get("text", ""), "ja"):
                    # SenseVoice ja CTC occasionally emits direct Simplified Chinese (e.g. '充电的地方') at high CTC prob
                    dur_s = max(0.0, float(sp.get("end", 0.0)) - float(sp.get("start", 0.0)))
                    for sub_sp in split_and_classify_utterance(sp.get("text", ""), dur_s, "ja", start_offset=float(sp.get("start", 0.0))):
                        if sub_sp.get("lang") in ("zh", "mixed"):
                            has_zh = True
                            sub_sp["scorable"] = False
                        segs_out.append(sub_sp)
                    continue
                if sp.get("lang") in ("zh", "mixed"):
                    has_zh = True
                    sp["scorable"] = False
                if sp.get("uncertain"):
                    sp["scorable"] = False
                segs_out.append(sp)
            if h_res.get("replaced"):
                has_zh = True
        elif h_res is not None and text and (h_res.get("replaced") or h_res.get("slots")):
            # P0-3 fallback when worker/mock supplied `replaced` or `slots` without full `segments`:
            # Carve out every replaced/disputed interval by exact character offsets (zero whitespace reliance!)
            carved = _carve_hybrid_intervals(text, total_dur_sec, target_lang, h_res.get("slots") or h_res.get("replaced") or [])
            for sp in carved:
                if sp.get("lang") in ("zh", "mixed"):
                    has_zh = True
                segs_out.append(sp)
            if h_res.get("replaced"):
                has_zh = True
        else:
            if not raw_segs and text:
                raw_segs = [{"start": 0.0, "end": total_dur_sec, "text": text}]
            for seg in raw_segs:
                st = (seg.get("text") or "").strip()
                if not st:
                    continue
                start_s = float(seg.get("start", 0.0))
                end_s = float(seg.get("end", start_s))
                sub_spans = split_and_classify_utterance(st, max(0.0, end_s - start_s), target_lang, start_offset=start_s)
                for sp in sub_spans:
                    if sp["lang"] in ("zh", "mixed"):
                        has_zh = True
                    segs_out.append(sp)

        resp_out: dict[str, Any] = {
            "ok": True,
            "verbatimTranscript": text,
            "detectedLang": detected_lang,
            "asrBackend": used_backend,
            "hasChineseBridge": has_zh or has_chinese_bridge(text, target_lang),
            "segments": segs_out,
            "latencyMs": int((time.time() - t0) * 1000),
        }
        if fallback_reason:
            resp_out["asrFallbackReason"] = fallback_reason
        if h_res is not None and h_res.get("replaced"):
            resp_out["replacedSpans"] = h_res["replaced"]
        return resp_out

    def generate_text(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1200,
        temperature: float = 0.3,
        task: str = "coach",
    ) -> tuple[str, str, int]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        if task == "reflection":
            # 3-State Memory Scheduler: unload warm ASR worker before deep session reflection
            self.hybrid_asr.shutdown()

        is_background = task in ("coach", "annotate")
        max_attempts = 3 if is_background else 1

        for attempt in range(max_attempts):
            if is_background:
                while self.has_live_priority_waiter():
                    time.sleep(0.025)

            preempted = False
            pieces: list[str] = []
            prompt_tokens = 0
            with self.gpu_lock:
                if is_background and attempt < max_attempts - 1 and self.has_live_priority_waiter():
                    preempted = True
                else:
                    self.state = task
                    try:
                        model, tokenizer = self.ensure_llm(model_name)
                        # Strict invariant: prompt_tokens + effective_max_tokens <= MAX_CONTEXT_TOKENS (4096) for EVERY task!
                        effective_max_tokens = min(max(64, int(max_tokens)), MAX_CONTEXT_TOKENS // 2)
                        sys_prompt = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
                        hist = messages[1:] if messages and messages[0].get("role") == "system" else messages
                        budgeted, prompt_tokens = trim_messages_to_token_budget(
                            tokenizer,
                            sys_prompt,
                            hist,
                            max_context_tokens=MAX_CONTEXT_TOKENS,
                            reserve_gen_tokens=effective_max_tokens,
                            enable_thinking=False,
                        )
                        prompt = self.format_prompt(tokenizer, budgeted, enable_thinking=False)
                        sampler = make_sampler(temp=max(0.0, float(temperature)))
                        for resp in stream_generate(
                            model,
                            tokenizer,
                            prompt=prompt,
                            max_tokens=effective_max_tokens,
                            sampler=sampler,
                        ):
                            if is_background and attempt < max_attempts - 1 and self.has_live_priority_waiter():
                                preempted = True
                                break
                            if resp.text:
                                pieces.append(resp.text)
                    finally:
                        _clear_mlx_cache()
                        if task == "reflection":
                            gc.collect()
                        self.state = "idle"
            if not preempted:
                return strip_think_tags("".join(pieces)), self.llm_name, prompt_tokens

        return "", self.llm_name, 0

    def stream_tokens(
        self,
        model_name: str,
        system_prompt: str,
        history: list[dict[str, str]],
        cancel_event: threading.Event,
        max_tokens: int = 220,
        temperature: float = 0.45,
        meta_out: dict[str, Any] | None = None,
    ):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        with self.live_priority(), self.gpu_lock:
            self.state = "live"
            model, tokenizer = self.ensure_llm(model_name)
            budgeted, prompt_tokens = trim_messages_to_token_budget(
                tokenizer,
                system_prompt,
                history,
                max_context_tokens=MAX_CONTEXT_TOKENS,
                reserve_gen_tokens=max(260, max_tokens + 40),
                enable_thinking=False,
            )
            if meta_out is not None:
                meta_out["promptTokens"] = prompt_tokens
                meta_out["keptMessages"] = len(budgeted) - 1
            prompt = self.format_prompt(tokenizer, budgeted, enable_thinking=False)
            sampler = make_sampler(temp=max(0.0, float(temperature)))
            in_think = False
            buf = ""
            try:
                for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
                    if cancel_event.is_set():
                        break
                    chunk = getattr(resp, "text", str(resp))
                    if not chunk:
                        continue
                    buf += chunk
                    if "<think>" in buf:
                        in_think = True
                    if in_think:
                        if "</think>" in buf:
                            buf = buf.split("</think>", 1)[1]
                            in_think = False
                        else:
                            continue
                    if buf:
                        yield buf
                        buf = ""
            finally:
                _clear_mlx_cache()
                self.state = "idle"


hub = ModelHub()

RE_KANA = re.compile(r"[\u3040-\u30FF]")
RE_HAN = re.compile(r"[\u4E00-\u9FFF]")
RE_LATIN = re.compile(r"[A-Za-z]")
RE_ABBREV = re.compile(r"(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|e\.g|i\.e|U\.S|U\.K)\.$", re.IGNORECASE)

# General Simplified-Chinese-exclusive characters (strictly NOT Japanese Jōyō/Shinjitai!)
# Every single glyph below has a distinct Japanese Shinjitai/Traditional counterpart (excludes shared Jōyō glyphs like 定/值/响/没/会/机/里/号/体/声/画/学/退/税/宝/充).
SC_ONLY_CHARS = set(
    "这个们说话么为办还给让对时进过种样电车书买卖东银续怎吗呢吧错钱饭馆图帮贵热边远长听见问题习练试语汉觉认识请谢欢爱开关门间厅铁站飞场网络脑码钟块张两谁哪儿头脸气岁历节庆乐难简单复杂经验报纸笔视频导师业务专现实际总结构计划备记录测评价标确应该选择决变换转发达运动产资费购订"
)

# Japanese Shinjitai / Traditional Kanji glyphs that do NOT appear in Simplified Chinese
JA_DISTINCT_KANJI = set(
    "図駅広転読売黒払歩戻辺経験薬楽雑銭満両遅帰桜応価仏営栄仮抜拡対観関気県権検語説話銀続電車書買東館時間開見長実発運動変総結記録評確決選択"
)

# Conservative high-precision Mandarin spoken cues (excludes ALL Japanese Kango, numeric counters like 一点, and `-的` compounds like 目的地/社会的責任).
# True JA+ZH intra-sentential code-switching is addressed via acoustic dual-hypothesis ASR (Phase 2.6), NEVER brittle regex whack-a-mole!
RE_ZH_GRAMMAR = re.compile(
    r"(?:那个|这个|怎么|什么|为什么|哪个|哪里|哪儿|"
    r"我要|我想|我是|我在|我有|我去|我来|我们|你们|他们|她们|"
    r"没有|不是|不会|不能|不想|不知道|"
    r"真的|很[\u4E00-\u9FFF]|太[\u4E00-\u9FFF]{1,3}了|不[\u4E00-\u9FFF]了|"
    r"[\u4E00-\u9FFF]+(?:吗|呢|吧|啊|呀)$)"
)


def strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "<think>" in cleaned:
        # Handle rare unclosed <think> tag before JSON object
        brace = cleaned.find("{")
        if brace != -1:
            cleaned = cleaned[brace:].strip()
        else:
            cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned


def has_mandarin_lexical_evidence(text: str) -> bool:
    if not text:
        return False
    if any(ch in SC_ONLY_CHARS for ch in text):
        return True
    if RE_ZH_GRAMMAR.search(text):
        return True
    return False


def has_ja_distinct_kanji(text: str) -> bool:
    return any(ch in JA_DISTINCT_KANJI for ch in text)


def has_chinese_bridge(text: str, target_lang: str) -> bool:
    if not text:
        return False
    if target_lang == "en":
        return bool(RE_HAN.search(text))
    if target_lang == "ja":
        # In Japanese mode, require positive Mandarin lexical/Simplified evidence!
        # NEVER flag pure Japanese Kanji nouns like 図書館 or 東京大学 as Chinese bridge!
        return has_mandarin_lexical_evidence(text)
    # Mixed mode
    return has_mandarin_lexical_evidence(text) or (bool(RE_HAN.search(text)) and bool(RE_LATIN.search(text)) and not bool(RE_KANA.search(text)))


def classify_segment_lang(text: str, dur_sec: float, target_lang: str) -> tuple[str, bool]:
    """
    Classify an atomic clause/span honestly:
    - Returns (lang, uncertain) where lang in {"en", "ja", "zh", "mixed", "uncertain", "unknown"}.
    - Ambiguous Kanji-only phrases in JA mode without Mandarin evidence return ("ja", True) or ("uncertain", True)
      so we NEVER falsely label pure Japanese as Chinese AND never force-score uncertain boundaries!
    """
    t = (text or "").strip()
    if not t:
        return "unknown", True

    has_kana = bool(RE_KANA.search(t))
    has_han = bool(RE_HAN.search(t))
    has_lat = bool(RE_LATIN.search(t))
    has_zh_cue = has_mandarin_lexical_evidence(t)
    short_or_boundary = dur_sec < 0.35 or len(t) <= 2

    if has_lat and has_han:
        if has_kana and not has_zh_cue:
            return "ja", True
        return "mixed", True

    if has_kana:
        # Critical Phase 2.5 fix: a clause containing BOTH kana AND positive Mandarin evidence
        # (e.g. "那个拉面店に行って" or "很好吃だった") is MIXED, NOT pure Japanese!
        if has_zh_cue:
            return "mixed", True
        return "ja", short_or_boundary

    if has_han and not has_lat:
        if target_lang == "en":
            return "zh", False
        # Japanese or mixed mode with pure Han (no kana):
        if has_zh_cue:
            return "zh", False
        if has_ja_distinct_kanji(t):
            # Clearly Japanese Shinjitai/Traditional Kanji (e.g. 図書館, 東京大学) with NO Mandarin grammar cues
            return "ja", short_or_boundary
        # Truly ambiguous shared Kanji (e.g. 昨日, 明日, 大学) -> mark uncertain, NEVER falsely flag as ZH!
        return "uncertain", True

    if has_lat:
        return "en", short_or_boundary

    return "unknown", True


def _split_atomic_spans(text: str, target_lang: str) -> list[str]:
    """Split an utterance into finer clause/script spans so mixed clauses are cleanly isolated."""
    # Step 1: Split on sentence/clause punctuation and whitespace separating scripts
    raw_clauses = [c.strip() for c in re.split(r"[、。，,！？!?.；;]+", text) if c.strip()]
    spans: list[str] = []

    for clause in raw_clauses:
        # Step 2: Further split on whitespace if clause mixes scripts or JA/ZH cues
        parts = [p.strip() for p in re.split(r"\s+", clause) if p.strip()]
        if len(parts) > 1 and (RE_HAN.search(clause) or RE_KANA.search(clause)):
            # Re-merge consecutive pure-Latin words so English phrases stay intact
            merged: list[str] = []
            for p in parts:
                p_lat_only = bool(RE_LATIN.search(p)) and not RE_HAN.search(p) and not RE_KANA.search(p)
                if merged and p_lat_only:
                    prev_lat_only = bool(RE_LATIN.search(merged[-1])) and not RE_HAN.search(merged[-1]) and not RE_KANA.search(merged[-1])
                    if prev_lat_only:
                        merged[-1] = merged[-1] + " " + p
                        continue
                merged.append(p)
            sub_items = merged
        else:
            sub_items = [clause]

        # Step 3: Within each item, split Latin runs from CJK runs, and split embedded Mandarin runs from Kana runs
        for item in sub_items:
            if RE_LATIN.search(item) and (RE_HAN.search(item) or RE_KANA.search(item)):
                for piece in re.findall(r"[A-Za-z][A-Za-z0-9'’\- ]*[A-Za-z0-9]|[A-Za-z]|[^\x00-\x7F]+", item):
                    ps = piece.strip()
                    if ps:
                        spans.append(ps)
            elif RE_KANA.search(item) and has_mandarin_lexical_evidence(item):
                # Separate contiguous CJK-Han chunks vs Kana-containing chunks when Mandarin grammar appears alongside kana
                # e.g. "那个拉面店に行って" -> ["那个拉面店", "に行って"], "很好吃だった" -> ["很好吃", "だった"]
                pieces = re.findall(r"[\u3040-\u30FFー]+|[\u4E00-\u9FFF]+", item)
                # Keep trailing kanji attached to kana if that kanji has NO Mandarin evidence and follows kana
                out_p: list[str] = []
                for pc in pieces:
                    if RE_HAN.search(pc) and not has_mandarin_lexical_evidence(pc) and out_p and RE_KANA.search(out_p[-1]):
                        out_p[-1] += pc
                    else:
                        out_p.append(pc)
                spans.extend([x for x in out_p if x])
            else:
                spans.append(item)
    return spans


def split_and_classify_utterance(
    text: str,
    total_dur_sec: float,
    target_lang: str,
    start_offset: float = 0.0,
) -> list[dict[str, Any]]:
    """Split utterance into clause/span-level language tags with proportional timestamps."""
    spans = _split_atomic_spans(text, target_lang)
    if not spans:
        return []
    total_chars = max(1, sum(len(s) for s in spans))
    cur_t = start_offset
    out: list[dict[str, Any]] = []
    for sp in spans:
        frac = len(sp) / total_chars
        dur = total_dur_sec * frac if total_dur_sec > 0 else max(0.4, len(sp) * 0.08)
        seg_lang, uncertain = classify_segment_lang(sp, dur, target_lang)
        # Skip pronunciation scoring on non-target or uncertain boundaries
        scorable = (not uncertain) and (seg_lang == target_lang or (target_lang == "mixed" and seg_lang in ("en", "ja")))
        out.append({
            "start": round(cur_t, 2),
            "end": round(cur_t + dur, 2),
            "text": sp,
            "lang": seg_lang,
            "boundaryKind": "char_proportional_estimate",
            "uncertain": uncertain,
            "scorable": scorable,
        })
        cur_t += dur
    return out


def _carve_hybrid_intervals(
    text: str,
    total_dur_sec: float,
    target_lang: str,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Preserve known Chinese replacement / disputed intervals inside space-free transcripts
    without re-guessing them via character heuristics, while still classifying surrounding target-language spans.
    """
    n_chars = max(1, len(text))
    locked: list[tuple[int, int, dict[str, Any]]] = []
    search_from = 0
    for it in items:
        c0 = it.get("charStart")
        c1 = it.get("charEnd")
        needle = it.get("chosen") or it.get("ja") or ""
        if isinstance(c0, int) and isinstance(c1, int) and 0 <= c0 < c1 <= len(text):
            pass
        elif needle:
            idx = text.find(needle, search_from)
            if idx == -1:
                idx = text.find(needle)
            if idx == -1:
                continue
            c0, c1 = idx, idx + len(needle)
        else:
            continue
        if locked and c0 < locked[-1][1]:
            continue
        search_from = c1
        locked.append((c0, c1, it))

    if not locked:
        return split_and_classify_utterance(text, total_dur_sec, target_lang, start_offset=0.0)

    out: list[dict[str, Any]] = []
    cursor = 0
    for c0, c1, meta in locked:
        if c0 > cursor:
            prefix = text[cursor:c0]
            if prefix.strip():
                t_s = total_dur_sec * (cursor / n_chars)
                t_d = total_dur_sec * ((c0 - cursor) / n_chars)
                out.extend(split_and_classify_utterance(prefix, t_d, target_lang, start_offset=t_s))
        span_str = text[c0:c1]
        a_s = meta.get("approxStartSec")
        a_e = meta.get("approxEndSec")
        if a_s is None or a_e is None:
            a_s = round(total_dur_sec * (c0 / n_chars), 2)
            a_e = round(total_dur_sec * (c1 / n_chars), 2)
        is_uncertain = bool(meta.get("uncertain", not bool(meta.get("chosen"))))
        out.append({
            "start": round(float(a_s), 2),
            "end": round(float(a_e), 2),
            "charStart": c0,
            "charEnd": c1,
            "text": span_str,
            "lang": "uncertain" if is_uncertain else "zh",
            "source": meta.get("source") or ("disputed_code_switch" if is_uncertain else "hybrid_replaced"),
            "boundaryKind": "ctc_approx_window",
            "jaCandidate": meta.get("ja") or "",
            "zhCandidate": meta.get("chosen") or meta.get("qwenZh") or meta.get("svZh") or "",
            "uncertain": is_uncertain,
            "scorable": False,
        })
        cursor = c1

    if cursor < len(text):
        suffix = text[cursor:]
        if suffix.strip():
            t_s = total_dur_sec * (cursor / n_chars)
            t_d = total_dur_sec * ((len(text) - cursor) / n_chars)
            out.extend(split_and_classify_utterance(suffix, t_d, target_lang, start_offset=t_s))
    return out


class DynamicSentenceBuffer:
    """
    Language-aware streaming clause splitter (stream2sentence):
    - Never chops Japanese after short fillers like 'そうですね、'
    - Never chops English abbreviations like 'Mr.' or 'e.g.'
    - Balances fast first-audio latency with natural prosodic phrasing!
    """

    def __init__(self, lang: str = "en") -> None:
        self.lang = lang
        self.buf = ""
        self.emitted_first = False

    def push(self, piece: str) -> list[str]:
        self.buf += piece
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            sent = self.buf[:cut].strip()
            self.buf = self.buf[cut:].lstrip()
            if sent:
                out.append(sent)
                self.emitted_first = True
        return out

    def flush(self) -> str:
        s = self.buf.strip()
        self.buf = ""
        return s

    def _find_cut(self) -> int | None:
        s = self.buf
        is_ja = self.lang == "ja" or bool(RE_KANA.search(s))
        if is_ja:
            for m in re.finditer(r"[。！？!?]", s):
                if m.end() >= 4:
                    return m.end()
            min_comma = 12 if not self.emitted_first else 18
            if len(s) >= min_comma:
                idx = s.find("、", min_comma - 4)
                if idx != -1:
                    return idx + 1
            return None

        for m in re.finditer(r"[.!?](?:\s|$)", s):
            prefix = s[: m.start() + 1]
            if RE_ABBREV.search(prefix):
                continue
            if len(prefix.strip()) >= 5:
                return m.end()
        min_clause = 26 if not self.emitted_first else 42
        if len(s) >= min_clause:
            for m in re.finditer(r"[,;—:]\s", s):
                if m.end() >= min_clause:
                    return m.end()
        return None


def pcm16_bytes_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


# ---------- HTTP Endpoints ----------

@app.get("/health")
def health() -> dict[str, Any]:
    mem = _memory_snapshot()
    w_mem = hub.hybrid_asr.worker_memory_mb()
    if w_mem:
        mem["asrWorkerRssMb"] = w_mem.get("rssMb", 0.0)
        mem["asrWorkerMetalActiveMb"] = w_mem.get("metalActiveMb", 0.0)
    ready_ok, ready_reason = check_hybrid_readiness()
    return {
        "running": True,
        "device": str(mx.default_device()),
        "state": hub.state,
        "llmModel": hub.llm_name or DEFAULT_LLM_MODEL,
        "whisperModel": hub.whisper_name,
        "asrBackend": hub.last_asr_backend,
        "asrFallbackReason": hub.last_asr_fallback_reason or ("" if ready_ok else ready_reason),
        "hybridAsrAvailable": is_hybrid_available(),
        "ttsEngine": tts_engine.status_name(),
        "acousticEngine": "praat-parselmouth",
        "maxContextTokens": MAX_CONTEXT_TOKENS,
        "memoryMb": mem,
    }


@app.get("/asr/live-turn/{turn_id}")
def api_get_live_turn_asr(turn_id: str):
    cached = hub.get_live_turn_asr(turn_id)
    if cached is None:
        return JSONResponse(status_code=404, content={"ok": False, "error": f"live turn ASR not found: {turn_id}"})
    return cached


class ASRRequest(BaseModel):
    audioBase64: str
    targetLang: str = "en"
    whisperModel: str = ""


@app.post("/asr")
async def api_asr(req: ASRRequest):
    try:
        wav_bytes = decode_base64_audio(req.audioBase64)
        res = await asyncio.to_thread(hub.transcribe_pcm16_or_wav, wav_bytes, req.targetLang, req.whisperModel)
        return res
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


class ChatJSONRequest(BaseModel):
    task: str = "coach"
    model: str = ""
    systemPrompt: str = "You are EchoTalk's Wise Language Mentor. Return strictly valid JSON."
    prompt: str
    temperature: float = 0.3
    maxTokens: int = 1200


@app.post("/chat/json")
async def api_chat_json(req: ChatJSONRequest):
    try:
        msgs = [
            {"role": "system", "content": req.systemPrompt},
            {"role": "user", "content": req.prompt},
        ]
        text, used_model, prompt_tokens = await asyncio.to_thread(
            hub.generate_text,
            req.model or DEFAULT_LLM_MODEL,
            msgs,
            req.maxTokens,
            req.temperature,
            req.task,
        )
        return {"ok": True, "text": text, "model": used_model, "promptTokens": prompt_tokens}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


class TTSRequest(BaseModel):
    text: str
    lang: str = "en"
    accent: str = "us"
    voice: str = ""


@app.post("/tts")
async def api_tts(req: TTSRequest):
    try:
        wav, backend = await asyncio.to_thread(tts_engine.synthesize_wav_with_meta, req.text, req.lang, req.accent, req.voice)
        return Response(content=wav, media_type="audio/wav", headers={"X-Local-TTS-Backend": backend})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


class AcousticRequest(BaseModel):
    audioBase64: str
    refText: str = ""
    lang: str = "en"
    accent: str = "us"
    drillCategory: str = ""


@app.post("/acoustic/analyze")
async def api_acoustic(req: AcousticRequest):
    try:
        user_wav = decode_base64_audio(req.audioBase64)
        ref_wav = None
        if req.refText.strip():
            try:
                ref_wav, _ = await asyncio.to_thread(
                    tts_engine.synthesize_wav_with_meta, req.refText.strip(), req.lang, req.accent, ""
                )
            except Exception:
                ref_wav = None
        report = await asyncio.to_thread(analyze_acoustic_pair, user_wav, ref_wav, req.lang, req.drillCategory)
        return {"ok": True, "report": report}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


# ---------- Local Real-Time Voice-to-Voice WebSocket (/ws/live) ----------

@app.websocket("/ws/live")
async def ws_local_live(ws: WebSocket):
    await ws.accept()
    lang = "en"
    accent = "us"
    sys_prompt = "You are EchoTalk's Wise Language Mentor. Reply warmly and concisely in 2 sentences."
    llm_model = DEFAULT_LLM_MODEL
    whisper_model = DEFAULT_WHISPER_MODEL
    tts_voice_en = "af_heart"
    tts_voice_ja = "jf_alpha"

    # Full history kept in memory; STRICTLY trimmed to <= 4096 tokens by real tokenizer on every turn!
    session_id = f"ls_{int(time.time() * 1000)}_{os.urandom(2).hex()}"
    conv_history: list[dict[str, str]] = []
    audio_buf = bytearray()
    active_task: asyncio.Task | None = None
    active_cancel = threading.Event()
    active_turn_id = ""
    turn_seq = 0
    send_lock = asyncio.Lock()

    async def send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(payload)

    async def cancel_active_turn(notify: bool = True) -> None:
        nonlocal active_task, active_cancel, active_turn_id
        if active_task and not active_task.done():
            t_int = time.perf_counter()
            cancelled_id = active_turn_id
            active_cancel.set()
            if notify:
                # Immediately notify client with cancelled turnId so queued & in-flight old packets are dropped!
                await send_json({
                    "type": "interrupted",
                    "interruptedTurnId": cancelled_id,
                    "cancelAckMs": round((time.perf_counter() - t_int) * 1000, 1),
                })
            try:
                await asyncio.wait_for(active_task, timeout=0.35)
            except Exception:
                active_task.cancel()
        active_cancel = threading.Event()

    async def run_spoken_reply(
        turn_id: str,
        user_text: str,
        cancel_ev: threading.Event,
        t1_srv: float,
        t2_srv: float,
        client_t0_ms: float | None = None,
        client_t1_ms: float | None = None,
        mode_name: str = "ptt",
        client_turn_seq: int | None = None,
    ) -> None:
        nonlocal conv_history
        conv_history.append({"role": "user", "content": user_text})
        # Also keep raw list bounded in RAM (tokenizer still strictly enforces 4096 tokens!)
        if len(conv_history) > 40:
            conv_history = conv_history[-40:]

        splitter = DynamicSentenceBuffer(lang=lang)
        full_reply: list[str] = []
        stream_meta: dict[str, Any] = {}
        t3_first_tok: float | None = None
        t4_first_clause: float | None = None
        t5_first_audio: float | None = None
        used_tts_backend = ""

        token_q: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def llm_worker():
            try:
                for tok in hub.stream_tokens(
                    llm_model,
                    sys_prompt,
                    list(conv_history),
                    cancel_ev,
                    max_tokens=220,
                    temperature=0.45,
                    meta_out=stream_meta,
                ):
                    if cancel_ev.is_set():
                        break
                    loop.call_soon_threadsafe(token_q.put_nowait, tok)
            except Exception as exc:
                loop.call_soon_threadsafe(token_q.put_nowait, f"__ERR__:{exc}")
            finally:
                loop.call_soon_threadsafe(token_q.put_nowait, None)

        threading.Thread(target=llm_worker, daemon=True).start()

        async def speak_clause(clause: str) -> None:
            nonlocal t4_first_clause, t5_first_audio, used_tts_backend
            spoken = re.sub(r"[*_`#]+", "", clause)
            spoken = re.sub(r"[（(][^）)]{0,120}[）)]", "", spoken).strip()
            if cancel_ev.is_set() or not spoken:
                return
            if t4_first_clause is None:
                t4_first_clause = time.perf_counter()
            spoken, reply_lang = tts_engine.resolve_tts_lang(spoken, lang)
            voice = tts_voice_ja if reply_lang == "ja" else tts_voice_en
            pcm, sr, backend = await asyncio.to_thread(tts_engine.synthesize_pcm24k_with_meta, spoken, reply_lang, accent, voice)
            used_tts_backend = backend
            if cancel_ev.is_set() or len(pcm) == 0:
                return
            slice_len = max(1600, int(sr * 0.2))
            for off in range(0, len(pcm), slice_len):
                if cancel_ev.is_set():
                    return
                if t5_first_audio is None:
                    t5_first_audio = time.perf_counter()
                chunk_bytes = pcm[off: off + slice_len].tobytes()
                await send_json({
                    "type": "audio_delta",
                    "turnId": turn_id,
                    "clientTurnSeq": client_turn_seq,
                    "data": base64.b64encode(chunk_bytes).decode("ascii"),
                    "sampleRate": sr,
                    "ttsBackend": backend,
                })

        while True:
            tok = await token_q.get()
            if tok is None or cancel_ev.is_set():
                break
            if tok.startswith("__ERR__:"):
                await send_json({"type": "error", "error": "本地模型推理出错：" + tok[8:]})
                return
            if t3_first_tok is None:
                t3_first_tok = time.perf_counter()
            full_reply.append(tok)
            await send_json({"type": "ai_transcript", "turnId": turn_id, "text": tok, "delta": True})
            for clause in splitter.push(tok):
                await speak_clause(clause)
                if cancel_ev.is_set():
                    break

        if not cancel_ev.is_set():
            tail = splitter.flush()
            if tail:
                await speak_clause(tail)
            final_text = "".join(full_reply).strip()
            if final_text:
                conv_history.append({"role": "assistant", "content": final_text})

            t_done = time.perf_counter()
            metrics = {
                "type": "metrics",
                "turnId": turn_id,
                "mode": mode_name,
                "promptTokens": stream_meta.get("promptTokens", 0),
                "maxContextTokens": MAX_CONTEXT_TOKENS,
                "ttsBackend": used_tts_backend,
                "clientT0Ms": client_t0_ms,
                "clientT1Ms": client_t1_ms,
                "asrMs": round((t2_srv - t1_srv) * 1000, 1),
                "llmFirstTokenMs": round((t3_first_tok - t2_srv) * 1000, 1) if t3_first_tok else 0.0,
                "firstClauseMs": round((t4_first_clause - t2_srv) * 1000, 1) if t4_first_clause else 0.0,
                "ttsFirstChunkMs": round((t5_first_audio - t4_first_clause) * 1000, 1) if (t5_first_audio and t4_first_clause) else 0.0,
                "serverFirstAudioMs": round((t5_first_audio - t1_srv) * 1000, 1) if t5_first_audio else 0.0,
                "serverTotalMs": round((t_done - t1_srv) * 1000, 1),
                "memoryMb": _memory_snapshot(),
            }
            await send_json(metrics)
            await send_json({"type": "turn_complete", "turnId": turn_id, "clientTurnSeq": client_turn_seq})

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")

            if mtype == "setup":
                lang = msg.get("lang") or "en"
                accent = msg.get("accent") or "us"
                sys_prompt = msg.get("systemPrompt") or sys_prompt
                llm_model = msg.get("llmModel") or DEFAULT_LLM_MODEL
                whisper_model = msg.get("whisperModel") or DEFAULT_WHISPER_MODEL
                tts_voice_en = msg.get("ttsVoiceEn") or "af_heart"
                tts_voice_ja = msg.get("ttsVoiceJa") or "jf_alpha"
                await send_json({
                    "type": "ready",
                    "provider": "local",
                    "sessionId": session_id,
                    "model": llm_model.split("/")[-1],
                    "inputSampleRate": 16000,
                    "outputSampleRate": 24000,
                    "maxContextTokens": MAX_CONTEXT_TOKENS,
                })

            elif mtype == "interrupt":
                await cancel_active_turn(notify=True)

            elif mtype == "audio":
                data_b64 = msg.get("data") or ""
                if data_b64:
                    if active_task and not active_task.done() and len(audio_buf) == 0:
                        await cancel_active_turn(notify=True)
                    audio_buf.extend(base64.b64decode(data_b64))

            elif mtype == "end_turn":
                if len(audio_buf) < 3200:  # < 100ms
                    audio_buf.clear()
                    continue
                t1_srv = time.perf_counter()
                client_t0 = msg.get("t0Ms")
                client_t1 = msg.get("t1Ms")
                client_turn_seq = msg.get("clientTurnSeq")
                mode_name = msg.get("mode") or "ptt"
                wav_bytes = pcm16_bytes_to_wav_bytes(bytes(audio_buf), 16000)
                audio_buf.clear()
                await cancel_active_turn(notify=False)

                turn_seq += 1
                this_turn_id = f"{session_id}_t{turn_seq}"
                with hub.live_priority():
                    asr = await asyncio.to_thread(hub.transcribe_pcm16_or_wav, wav_bytes, lang, whisper_model)
                t2_srv = time.perf_counter()
                hub.remember_live_turn_asr(this_turn_id, asr)
                heard = (asr.get("verbatimTranscript") or "").strip()
                if not heard:
                    await send_json({
                        "type": "user_transcript",
                        "turnId": this_turn_id,
                        "clientTurnSeq": client_turn_seq,
                        "text": "",
                        "empty": True,
                        "delta": False,
                    })
                    await send_json({
                        "type": "turn_complete",
                        "turnId": this_turn_id,
                        "clientTurnSeq": client_turn_seq,
                        "empty": True,
                    })
                    continue
                active_turn_id = this_turn_id
                await send_json({
                    "type": "user_transcript",
                    "turnId": active_turn_id,
                    "clientTurnSeq": client_turn_seq,
                    "text": heard,
                    "delta": False,
                })
                active_cancel = threading.Event()
                active_task = asyncio.create_task(
                    run_spoken_reply(
                        active_turn_id,
                        heard,
                        active_cancel,
                        t1_srv,
                        t2_srv,
                        client_t0,
                        client_t1,
                        mode_name,
                        client_turn_seq,
                    )
                )

            elif mtype == "text":
                txt = (msg.get("text") or "").strip()
                if not txt:
                    continue
                t_now = time.perf_counter()
                await cancel_active_turn(notify=False)
                turn_seq += 1
                active_turn_id = f"{session_id}_t{turn_seq}"
                active_cancel = threading.Event()
                active_task = asyncio.create_task(
                    run_spoken_reply(active_turn_id, txt, active_cancel, t_now, t_now, msg.get("t0Ms"), msg.get("t1Ms"), "text")
                )

    except WebSocketDisconnect:
        active_cancel.set()
    except Exception as exc:
        active_cancel.set()
        try:
            await send_json({"type": "error", "error": str(exc)})
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("ECHOTALK_LOCAL_PORT", "3891"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
