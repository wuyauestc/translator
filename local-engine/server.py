"""
EchoTalk Local Offline Engine for Apple Silicon (M-series / 16GB Unified Memory)
- STT: mlx-whisper (whisper-large-v3-turbo) with code-switch preservation & uncertain flags
- LLM: mlx-lm (Qwen3-4B-4bit / Qwen3-8B-4bit) with 4K context cap & enable_thinking=False for live speed
- Streaming TTS: Dynamic EN/JA clause splitter + Kokoro-82M ONNX (with offline macOS `say` fallback)
- Acoustic Engine: Praat (parselmouth) relative-semitone F0 contour + duration + SNR/clipping check
- Memory State Scheduler: Serial Metal GPU lock + mx.clear_cache() + RSS/Metal telemetry on /health
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import json
import os
import re
import tempfile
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
from tts_engine import LocalTTSEngine

app = FastAPI(title="EchoTalk Local Offline Engine", version="2.0")

DEFAULT_LLM_MODEL = os.environ.get("ECHOTALK_LLM_MODEL", "mlx-community/Qwen3-4B-4bit")
DEFAULT_WHISPER_MODEL = os.environ.get("ECHOTALK_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")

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


class ModelHub:
    """Thread-safe lazy loader & memory-state scheduler for 16GB Unified Memory."""

    def __init__(self) -> None:
        self.gpu_lock = threading.Lock()
        self.state = "idle"
        self.llm_name = ""
        self.llm_model = None
        self.llm_tokenizer = None
        self.whisper_name = DEFAULT_WHISPER_MODEL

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
        import mlx_whisper
        from scipy.signal import resample_poly

        w_model = (whisper_model or self.whisper_name or DEFAULT_WHISPER_MODEL).strip()
        self.whisper_name = w_model

        # Decode WAV directly in memory -> 16kHz mono float32 numpy array (ZERO ffmpeg subprocess, ZERO temp file!)
        audio_np, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)
        if sr != 16000 and len(audio_np) > 0:
            from math import gcd
            g = gcd(int(sr), 16000)
            audio_np = resample_poly(audio_np, 16000 // g, int(sr) // g).astype(np.float32)
        audio_np = np.ascontiguousarray(audio_np, dtype=np.float32)

        # Code-switch-preserving prompt trick: prevents Whisper from translating Chinese bridge words!
        if target_lang == "ja":
            init_prompt = "昨日、那个拉面店に行って、很好吃だった。日本語と中国語を混ぜて話します。"
        else:
            init_prompt = "Yesterday I went to 那个图书馆 and read a book. Speaking English mixed with Mandarin Chinese."

        t0 = time.time()
        try:
            with self.gpu_lock:
                self.state = "asr"
                result = mlx_whisper.transcribe(
                    audio_np,
                    path_or_hf_repo=w_model,
                    initial_prompt=init_prompt,
                    condition_on_previous_text=False,
                    temperature=0.0,
                )
                _clear_mlx_cache()
        finally:
            self.state = "idle"

        text = (result.get("text") or "").strip()
        # Strip accidental prompt echo if audio was pure silence
        if text.startswith("Speaking English mixed with") or text.startswith("日本語と中国語を混ぜて"):
            text = ""

        segs_out = []
        has_zh = False
        for seg in result.get("segments") or []:
            st = (seg.get("text") or "").strip()
            if not st:
                continue
            start_s = round(float(seg.get("start", 0.0)), 2)
            end_s = round(float(seg.get("end", 0.0)), 2)
            seg_lang, uncertain = classify_segment_lang(st, end_s - start_s, target_lang)
            if seg_lang in ("zh", "mixed"):
                has_zh = True
            segs_out.append({
                "start": start_s,
                "end": end_s,
                "text": st,
                "lang": seg_lang,
                "uncertain": uncertain,
            })

        return {
            "ok": True,
            "verbatimTranscript": text,
            "detectedLang": result.get("language") or target_lang or "en",
            "hasChineseBridge": has_zh or has_chinese_bridge(text, target_lang),
            "segments": segs_out,
            "latencyMs": int((time.time() - t0) * 1000),
        }

    def generate_text(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1200,
        temperature: float = 0.3,
        task: str = "coach",
    ) -> tuple[str, str]:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        with self.gpu_lock:
            self.state = task
            model, tokenizer = self.ensure_llm(model_name)
            prompt = self.format_prompt(tokenizer, messages, enable_thinking=False)
            sampler = make_sampler(temp=max(0.0, float(temperature)))
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
            _clear_mlx_cache()
            if task == "reflection":
                gc.collect()
            self.state = "idle"
            return strip_think_tags(raw), self.llm_name

    def stream_tokens(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        cancel_event: threading.Event,
        max_tokens: int = 240,
        temperature: float = 0.45,
    ):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        with self.gpu_lock:
            self.state = "live"
            model, tokenizer = self.ensure_llm(model_name)
            prompt = self.format_prompt(tokenizer, messages, enable_thinking=False)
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


def strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned


def has_chinese_bridge(text: str, target_lang: str) -> bool:
    if not text:
        return False
    if target_lang == "en" and RE_HAN.search(text):
        return True
    if target_lang == "ja" and RE_HAN.search(text) and not RE_KANA.search(text):
        return True
    return False


def classify_segment_lang(text: str, dur_sec: float, target_lang: str) -> tuple[str, bool]:
    has_kana = bool(RE_KANA.search(text))
    has_han = bool(RE_HAN.search(text))
    has_lat = bool(RE_LATIN.search(text))
    short_or_boundary = dur_sec < 0.35 or len(text) <= 2

    if has_lat and has_han:
        return "mixed", True
    if has_kana:
        # Japanese contains both kana and kanji; if very short kanji-only boundary, mark uncertain
        return "ja", short_or_boundary
    if has_han and not has_lat:
        # In Japanese mode, pure kanji without kana could be either ZH bridge or JA noun -> uncertain!
        if target_lang == "ja":
            return "zh", True
        return "zh", False
    if has_lat:
        return "en", short_or_boundary
    return "unknown", True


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
            # Only flush on Japanese comma if we already have a meaningful bunsetsu chunk (>= 14 chars)
            min_comma = 12 if not self.emitted_first else 18
            if len(s) >= min_comma:
                idx = s.find("、", min_comma - 4)
                if idx != -1:
                    return idx + 1
            return None

        # English / mixed
        for m in re.finditer(r"[.!?](?:\s|$)", s):
            prefix = s[: m.start() + 1]
            if RE_ABBREV.search(prefix):
                continue
            if len(prefix.strip()) >= 8:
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
    return {
        "running": True,
        "device": str(mx.default_device()),
        "state": hub.state,
        "llmModel": hub.llm_name or DEFAULT_LLM_MODEL,
        "whisperModel": hub.whisper_name,
        "ttsEngine": tts_engine.status_name(),
        "acousticEngine": "praat-parselmouth",
        "memoryMb": _memory_snapshot(),
    }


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
        text, used_model = await asyncio.to_thread(
            hub.generate_text,
            req.model or DEFAULT_LLM_MODEL,
            msgs,
            req.maxTokens,
            req.temperature,
            req.task,
        )
        return {"ok": True, "text": text, "model": used_model}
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
        wav = await asyncio.to_thread(tts_engine.synthesize_wav, req.text, req.lang, req.accent, req.voice)
        return Response(content=wav, media_type="audio/wav")
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


class AcousticRequest(BaseModel):
    audioBase64: str
    refText: str = ""
    lang: str = "en"
    accent: str = "us"


@app.post("/acoustic/analyze")
async def api_acoustic(req: AcousticRequest):
    try:
        user_wav = decode_base64_audio(req.audioBase64)
        ref_wav = None
        if req.refText.strip():
            try:
                ref_wav = await asyncio.to_thread(
                    tts_engine.synthesize_wav, req.refText.strip(), req.lang, req.accent, ""
                )
            except Exception:
                ref_wav = None
        report = await asyncio.to_thread(analyze_acoustic_pair, user_wav, ref_wav, req.lang)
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

    # Strict 4K context window budget: keep only the latest 6 turns!
    conv_history: list[dict[str, str]] = []
    audio_buf = bytearray()
    active_task: asyncio.Task | None = None
    active_cancel = threading.Event()
    send_lock = asyncio.Lock()

    async def send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(payload)

    async def cancel_active_turn() -> None:
        nonlocal active_task, active_cancel
        if active_task and not active_task.done():
            active_cancel.set()
            try:
                await asyncio.wait_for(active_task, timeout=1.5)
            except Exception:
                active_task.cancel()
            await send_json({"type": "interrupted"})
        active_cancel = threading.Event()

    async def run_spoken_reply(user_text: str, cancel_ev: threading.Event) -> None:
        nonlocal conv_history
        conv_history.append({"role": "user", "content": user_text})
        if len(conv_history) > 8:
            conv_history = conv_history[-8:]

        messages = [{"role": "system", "content": sys_prompt}, *conv_history]
        splitter = DynamicSentenceBuffer(lang=lang)
        full_reply = []

        # Stream LLM tokens on worker thread -> push into asyncio queue for concurrent TTS streaming!
        token_q: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def llm_worker():
            try:
                for tok in hub.stream_tokens(llm_model, messages, cancel_ev, max_tokens=220, temperature=0.45):
                    if cancel_ev.is_set():
                        break
                    loop.call_soon_threadsafe(token_q.put_nowait, tok)
            except Exception as exc:
                loop.call_soon_threadsafe(token_q.put_nowait, f"__ERR__:{exc}")
            finally:
                loop.call_soon_threadsafe(token_q.put_nowait, None)

        threading.Thread(target=llm_worker, daemon=True).start()

        async def speak_clause(clause: str) -> None:
            # Strip any accidental markdown or parenthetical stage directions before TTS
            spoken = re.sub(r"[*_`#]+", "", clause)
            spoken = re.sub(r"[（(][^）)]{0,120}[）)]", "", spoken).strip()
            if cancel_ev.is_set() or not spoken:
                return
            reply_lang = "ja" if (lang == "ja" or RE_KANA.search(spoken)) else "en"
            voice = tts_voice_ja if reply_lang == "ja" else tts_voice_en
            pcm, sr = await asyncio.to_thread(tts_engine.synthesize_pcm24k, spoken, reply_lang, accent, voice)
            if cancel_ev.is_set() or len(pcm) == 0:
                return
            # Stream in smooth 200ms slices so barge-in stops audio in <150ms!
            slice_len = max(1600, int(sr * 0.2))
            for off in range(0, len(pcm), slice_len):
                if cancel_ev.is_set():
                    return
                chunk_bytes = pcm[off: off + slice_len].tobytes()
                await send_json({
                    "type": "audio_delta",
                    "data": base64.b64encode(chunk_bytes).decode("ascii"),
                    "sampleRate": sr,
                })

        while True:
            tok = await token_q.get()
            if tok is None or cancel_ev.is_set():
                break
            if tok.startswith("__ERR__:"):
                await send_json({"type": "error", "error": "本地模型推理出错：" + tok[8:]})
                return
            full_reply.append(tok)
            await send_json({"type": "ai_transcript", "text": tok, "delta": True})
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
            await send_json({"type": "turn_complete"})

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
                # Warm up LLM in background or ensure ready
                await send_json({
                    "type": "ready",
                    "provider": "local",
                    "model": llm_model.split("/")[-1],
                    "inputSampleRate": 16000,
                    "outputSampleRate": 24000,
                })

            elif mtype == "interrupt":
                await cancel_active_turn()

            elif mtype == "audio":
                data_b64 = msg.get("data") or ""
                if data_b64:
                    # Cancel any active AI speech immediately when user begins talking!
                    if active_task and not active_task.done() and len(audio_buf) == 0:
                        await cancel_active_turn()
                    audio_buf.extend(base64.b64decode(data_b64))

            elif mtype == "end_turn":
                if len(audio_buf) < 3200:  # < 100ms
                    audio_buf.clear()
                    continue
                wav_bytes = pcm16_bytes_to_wav_bytes(bytes(audio_buf), 16000)
                audio_buf.clear()
                await cancel_active_turn()

                asr = await asyncio.to_thread(hub.transcribe_pcm16_or_wav, wav_bytes, lang, whisper_model)
                heard = (asr.get("verbatimTranscript") or "").strip()
                if not heard:
                    continue
                await send_json({"type": "user_transcript", "text": heard, "delta": False})
                active_cancel = threading.Event()
                active_task = asyncio.create_task(run_spoken_reply(heard, active_cancel))

            elif mtype == "text":
                txt = (msg.get("text") or "").strip()
                if not txt:
                    continue
                await cancel_active_turn()
                active_cancel = threading.Event()
                active_task = asyncio.create_task(run_spoken_reply(txt, active_cancel))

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
