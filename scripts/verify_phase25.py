#!/usr/bin/env python3
"""
EchoTalk Phase 2.5 Reproducible End-to-End Verification Suite
Explicitly distinguishes:
  [REAL M5 HARDWARE]  - Apple Silicon MLX Whisper + Qwen3-4B + Kokoro/say + Praat + macOS sysctl/lsof
  [BROWSER SIMULATED] - Headless Chrome CDP UI & speechSynthesis mock tests on an isolated blank profile

Usage:
  local-engine/.venv/bin/python scripts/verify_phase25.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "local-engine"))
from asr_eval import evaluate_asr_case, summarize_asr_corpus  # noqa: E402
GO_BIN = ROOT / "dist" / "echotalk"
LOCAL_ENGINE_URL = os.environ.get("ECHOTALK_LOCAL_URL", "http://127.0.0.1:3891")
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def http_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return resp.status, dict(resp.headers), json.loads(raw) if raw.startswith(("{", "[")) else {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, dict(e.headers), parsed


def http_bytes(url: str, timeout: float = 20.0) -> tuple[int, dict, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def synth_mixed_wav(parts: list[tuple[str, str]], sr: int = 16000) -> bytes:
    """
    Synthesize clean mixed-language audio clips locally using macOS offline `say`
    (Samantha for EN, Tingting for ZH, Kyoko for JA) — 100% offline, no external network!
    """
    voice_map = {"en": "Samantha", "zh": "Tingting", "ja": "Kyoko"}
    chunks: list[np.ndarray] = []
    gap = np.zeros(int(sr * 0.08), dtype=np.int16)
    for lang, text in parts:
        v = voice_map.get(lang, "Samantha")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp = tf.name
        try:
            subprocess.run(
                ["say", "-v", v, text, "-o", tmp, f"--data-format=LEI16@{sr}"],
                check=True,
                capture_output=True,
                timeout=15,
            )
            data, _ = sf.read(tmp, dtype="int16", always_2d=False)
            if data.ndim > 1:
                data = data[:, 0]
            chunks.append(np.ascontiguousarray(data, dtype=np.int16))
            chunks.append(gap)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    merged = np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.int16)
    buf = __import__("io").BytesIO()
    sf.write(buf, merged, sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get_swap_mb() -> dict[str, Any]:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True).strip()
    m_used = re.search(r"used\s*=\s*([\d.]+)M", out)
    m_total = re.search(r"total\s*=\s*([\d.]+)M", out)
    return {
        "raw": out,
        "usedMb": float(m_used.group(1)) if m_used else -1.0,
        "totalMb": float(m_total.group(1)) if m_total else -1.0,
    }


def get_memory_pressure() -> str:
    try:
        out = subprocess.check_output(["memory_pressure", "-Q"], text=True, timeout=5)
        for line in out.splitlines():
            if "free percentage" in line.lower() or "normal" in line.lower() or "warn" in line.lower():
                return line.strip()
        return out.strip().splitlines()[-1] if out.strip() else "unknown"
    except Exception as exc:
        return f"unavailable ({exc})"


def check_outbound_tcp(pids: list[int]) -> list[str]:
    if not pids:
        return []
    # Also include any child processes of watched PIDs (e.g. Chrome renderer/network subprocesses)
    all_pids = set(pids)
    try:
        pgrep_out = subprocess.run(
            ["pgrep", "-P", ",".join(str(p) for p in pids)],
            capture_output=True,
            text=True,
        ).stdout.split()
        for cp in pgrep_out:
            if cp.isdigit():
                all_pids.add(int(cp))
    except Exception:
        pass

    pid_arg = ",".join(str(p) for p in sorted(all_pids))
    res = subprocess.run(["lsof", "-nP", "-a", "-p", pid_arg, "-iTCP"], capture_output=True, text=True)
    non_loopback = []
    for line in res.stdout.splitlines()[1:]:
        if "LISTEN" in line:
            continue
        if "->" in line:
            remote = line.split("->", 1)[1].split()[0]
            if not (remote.startswith("127.0.0.1:") or remote.startswith("[::1]:") or remote.startswith("localhost:")):
                non_loopback.append(line.strip())
    return non_loopback


class IndependentOutboundMonitor:
    """
    Runs in a dedicated OS thread (completely independent of asyncio & synchronous HTTP calls!)
    from before Stage 1 until after Stage 4, recording per-stage sample counts and max sampling gap.
    """

    def __init__(self, base_pids: list[int], interval_sec: float = 0.25) -> None:
        self.pids = set(base_pids)
        self.interval_sec = interval_sec
        self.stage = "init"
        self.stage_samples: dict[str, int] = {}
        self.total_samples = 0
        self.max_gap_ms = 0.0
        self.leaks: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def add_pid(self, pid: int) -> None:
        with self._lock:
            self.pids.add(pid)

    def set_stage(self, name: str) -> None:
        with self._lock:
            self.stage = name
            self.stage_samples.setdefault(name, 0)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=3.0)
        with self._lock:
            return {
                "totalSamples": self.total_samples,
                "perStageSamples": dict(self.stage_samples),
                "maxSampleGapMs": round(self.max_gap_ms, 1),
                "nonLoopbackOutboundSockets": list(self.leaks),
            }

    def _run(self) -> None:
        last_ts = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            if self.total_samples > 0:
                gap_ms = (now - last_ts) * 1000.0
                if gap_ms > self.max_gap_ms:
                    self.max_gap_ms = gap_ms
            last_ts = now
            with self._lock:
                cur_pids = list(self.pids)
                cur_stage = self.stage
            found = check_outbound_tcp(cur_pids)
            with self._lock:
                self.total_samples += 1
                self.stage_samples[cur_stage] = self.stage_samples.get(cur_stage, 0) + 1
                if found:
                    self.leaks.extend(found)
            self._stop.wait(self.interval_sec)


async def run_browser_cdp_checks(base_url: str, net_monitor: IndependentOutboundMonitor | None = None) -> dict[str, Any]:
    """[BROWSER SIMULATED] Run real headless Chrome CDP tests against isolated EchoTalk instance."""
    if not os.path.exists(CHROME_BIN):
        return {"skipped": True, "reason": "Google Chrome not installed"}

    cdp_port = get_free_port()
    user_data = tempfile.mkdtemp(prefix="echotalk-cdp-")
    chrome_proc = subprocess.Popen(
        [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-background-networking",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data}",
            "--window-size=1280,820",
            base_url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if net_monitor is not None:
        net_monitor.add_pid(chrome_proc.pid)
    try:
        ws_url = ""
        for _ in range(40):
            try:
                _, _, targets = http_json(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0)
                if isinstance(targets, list):
                    for t in targets:
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Chrome CDP target did not start")

        async with websockets.connect(ws_url, max_size=8_000_000) as ws:
            req_id = 0

            async def cdp(method: str, params: dict | None = None):
                nonlocal req_id
                req_id += 1
                my_id = req_id
                await ws.send(json.dumps({"id": my_id, "method": method, "params": params or {}}))
                while True:
                    raw = await ws.recv()
                    msg = json.loads(raw)
                    if msg.get("id") == my_id:
                        return msg.get("result", {})

            await cdp("Runtime.enable")
            await asyncio.sleep(1.2)

            # 1. Navigate to Drills Studio, select /θ/ vs /s/, DO NOT record, click Save TWICE!
            js_drill = """
            (async () => {
              document.querySelector('[data-view="drills"]')?.click();
              await new Promise(r => setTimeout(r, 400));
              const items = [...document.querySelectorAll('.drill-item-btn')];
              const th = items.find(b => b.textContent.includes('/θ/') || b.textContent.includes('咬舌'));
              if (th) th.click();
              await new Promise(r => setTimeout(r, 250));
              const pillBefore = document.getElementById('dr-speaking-state-pill')?.textContent || '';
              document.getElementById('dr-save-profile')?.click();
              await new Promise(r => setTimeout(r, 250));
              document.getElementById('dr-save-profile')?.click();
              await new Promise(r => setTimeout(r, 300));
              const prof = await (await fetch('/api/profile')).json();
              const overflow = document.documentElement.scrollWidth > window.innerWidth;
              return {
                pillBefore,
                skillsCount: (prof.profile?.pronunciationSkills || []).length,
                compactMemory: prof.compactMemory || '',
                horizontalOverflow: overflow
              };
            })()
            """
            r1 = await cdp("Runtime.evaluate", {"expression": js_drill, "awaitPromise": True, "returnByValue": True})
            drill_res = r1.get("result", {}).get("value", {})

            # 1b. Incremental blind-listening Q1 save -> Q2 save in same drill session MUST record 2 (not 1)!
            js_inc_quiz = """
            (async () => {
              const OrigAudio = window.Audio;
              window.Audio = function() { return { play: () => Promise.resolve(), pause: () => {} }; };
              try {
                document.getElementById('dr-quiz-play')?.click();
                await new Promise(r => setTimeout(r, 80));
                document.querySelector('.quiz-choice-btn')?.click();
                await new Promise(r => setTimeout(r, 80));
                document.getElementById('dr-save-profile')?.click();
                await new Promise(r => setTimeout(r, 220));

                document.getElementById('dr-quiz-play')?.click();
                await new Promise(r => setTimeout(r, 80));
                document.querySelector('.quiz-choice-btn')?.click();
                await new Promise(r => setTimeout(r, 80));
                document.getElementById('dr-save-profile')?.click();
                await new Promise(r => setTimeout(r, 260));

                const prof = await (await fetch('/api/profile')).json();
                return {
                  listeningTotal: prof.profile?.drillStats?.listeningTotal || 0,
                  skillsCount: (prof.profile?.pronunciationSkills || []).length
                };
              } finally {
                window.Audio = OrigAudio;
              }
            })()
            """
            r_quiz = await cdp("Runtime.evaluate", {"expression": js_inc_quiz, "awaitPromise": True, "returnByValue": True})
            quiz_res = r_quiz.get("result", {}).get("value", {})

            # 2. Multi-Tab Offline Protection (P0-1):
            # Reset server to online first, open Tab B so BOTH tabs hold online config,
            # then click Offline in Tab A, and change learning level in Tab B!
            await cdp("Runtime.evaluate", {
                "expression": "fetch('/api/settings/offline', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({offlineStrict:false, confirmExitOffline:true})}).then(()=>location.reload())",
                "awaitPromise": True,
            })
            await asyncio.sleep(1.0)
            _, _, tab_b_info = http_json(f"http://127.0.0.1:{cdp_port}/json/new?{urllib.parse.quote(base_url, safe=':/')}", method="PUT")
            tab_b_ws = tab_b_info.get("webSocketDebuggerUrl", "")
            assert tab_b_ws, f"Failed to open Tab B: {tab_b_info}"

            async with websockets.connect(tab_b_ws, max_size=8_000_000) as ws_b:
                b_id = 0

                async def cdp_b(method: str, params: dict | None = None):
                    nonlocal b_id
                    b_id += 1
                    my_id = b_id
                    await ws_b.send(json.dumps({"id": my_id, "method": method, "params": params or {}}))
                    while True:
                        m_b = json.loads(await ws_b.recv())
                        if m_b.get("id") == my_id:
                            return m_b.get("result", {})

                await cdp_b("Runtime.enable")
                # Wait until Tab B finishes init() in online mode!
                await cdp_b("Runtime.evaluate", {
                    "expression": """
                    (async () => {
                      for (let i = 0; i < 30; i++) {
                        const btn = document.getElementById('btn-toggle-offline');
                        if (btn && btn.textContent.includes('云端')) break;
                        await new Promise(r => setTimeout(r, 100));
                      }
                      return true;
                    })()
                    """,
                    "awaitPromise": True,
                })

                # Now Tab A clicks #btn-toggle-offline -> enters strict offline!
                await cdp("Runtime.evaluate", {
                    "expression": "(async()=>{ document.getElementById('btn-toggle-offline')?.click(); await new Promise(r=>setTimeout(r, 450)); })()",
                    "awaitPromise": True,
                })

                # Now Tab B adjusts learning level to 'advanced' WITHOUT touching offline button!
                js_tab_b = """
                (async () => {
                  const sel = document.getElementById('level-select');
                  sel.value = 'advanced';
                  sel.dispatchEvent(new Event('change'));
                  await new Promise(r => setTimeout(r, 450));
                  const cfg = await (await fetch('/api/settings')).json();
                  return {
                    serverOfflineStrict: cfg.settings?.offlineStrict,
                    serverEngine: cfg.settings?.engine,
                    serverLevel: cfg.settings?.level,
                    tabBPillOffline: document.getElementById('btn-toggle-offline')?.classList.contains('is-offline')
                  };
                })()
                """
                rb = await cdp_b("Runtime.evaluate", {"expression": js_tab_b, "awaitPromise": True, "returnByValue": True})
                multitab_res = rb.get("result", {}).get("value", {})

            # 3. Simulate OfflineStrict + /api/tts failure + mock cloud voice {localService: false}
            js_tts = """
            (async () => {
              let spokenCount = 0;
              let spokenVoice = null;
              window.speechSynthesis.getVoices = () => [{ name: 'Google test', lang: 'en-US', localService: false }];
              window.speechSynthesis.speak = (u) => { spokenCount++; spokenVoice = u.voice?.name || 'default'; if (u.onend) u.onend(); };
              const OrigAudio = window.Audio;
              window.Audio = function() {
                return {
                  play: () => Promise.reject(new Error('simulated local tts fail')),
                  pause: () => {}
                };
              };
              try {
                window.EchoAudio.setOfflineStrict(true);
                const out = await window.EchoAudio.speakTTS({ text: 'Hello offline test', lang: 'en', offlineStrict: true });
                return { out, spokenCount, spokenVoice };
              } finally {
                window.Audio = OrigAudio;
              }
            })()
            """
            r2 = await cdp("Runtime.evaluate", {"expression": js_tts, "awaitPromise": True, "returnByValue": True})
            tts_res = r2.get("result", {}).get("value", {})

            return {
                "drillBlankSaveTwice": drill_res,
                "incrementalBlindListeningTwoSaves": quiz_res,
                "multiTabOfflineProtection": multitab_res,
                "offlineBrowserTTSGuard": tts_res,
            }
    finally:
        chrome_proc.terminate()
        try:
            chrome_proc.wait(timeout=3)
        except Exception:
            chrome_proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)


async def run_live_ws_benchmarks(go_port: int) -> dict[str, Any]:
    """[REAL M5 HARDWARE] End-to-end Go -> MLX Whisper + Qwen3-4B + Kokoro/say WebSocket benchmarks."""
    ws_url = f"ws://127.0.0.1:{go_port}/ws/live?provider=local&lang=en&level=intermediate&feedbackStyle=sage"
    wav_ptt = synth_mixed_wav([("en", "I forgot to bring my"), ("zh", "充电宝")])
    pcm_ptt, sr = sf.read(__import__("io").BytesIO(wav_ptt), dtype="int16", always_2d=False)
    pcm_bytes = pcm_ptt.tobytes()

    ptt_runs = []
    hf_runs = []
    barge_in_ms = None
    prompt_tokens_seen = []

    async with websockets.connect(ws_url, max_size=16_000_000) as ws:
        # Wait for ready
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
        assert ready.get("type") == "ready", f"Expected ready, got {ready}"

        async def do_voice_turn(mode: str, vad_hold_ms: float) -> dict[str, Any]:
            # Stream PCM in 80ms slices (1280 samples = 2560 bytes)
            for off in range(0, len(pcm_bytes), 2560):
                b64 = base64.b64encode(pcm_bytes[off: off + 2560]).decode("ascii")
                await ws.send(json.dumps({"type": "audio", "data": b64}))
            t0 = time.perf_counter() * 1000.0
            if vad_hold_ms > 0:
                await asyncio.sleep(vad_hold_ms / 1000.0)
            t1 = time.perf_counter() * 1000.0
            await ws.send(json.dumps({"type": "end_turn", "t0Ms": round(t0, 1), "t1Ms": round(t1, 1), "mode": mode}))

            t6_first_audio = None
            user_txt = ""
            ai_chunks = []
            metrics = {}
            tts_backend = ""
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=45))
                mt = msg.get("type")
                if mt == "user_transcript":
                    user_txt = msg.get("text", "")
                elif mt == "ai_transcript":
                    ai_chunks.append(msg.get("text", ""))
                elif mt == "audio_delta":
                    if t6_first_audio is None:
                        t6_first_audio = time.perf_counter() * 1000.0
                        tts_backend = msg.get("ttsBackend", "")
                elif mt == "metrics":
                    metrics = msg
                elif mt == "turn_complete":
                    break
                elif mt == "error":
                    raise RuntimeError(f"Live WS error: {msg}")
            return {
                "mode": mode,
                "userTranscript": user_txt,
                "aiReplyPreview": "".join(ai_chunks)[:90],
                "ttsBackend": tts_backend or metrics.get("ttsBackend", ""),
                "promptTokens": metrics.get("promptTokens", 0),
                "asrMs": metrics.get("asrMs", 0),
                "llmFirstTokenMs": metrics.get("llmFirstTokenMs", 0),
                "firstClauseMs": metrics.get("firstClauseMs", 0),
                "ttsFirstChunkMs": metrics.get("ttsFirstChunkMs", 0),
                "t6MinusT1Ms": round(t6_first_audio - t1, 1) if t6_first_audio else -1,
                "t6MinusT0Ms": round(t6_first_audio - t0, 1) if t6_first_audio else -1,
                "vadHoldSimulatedMs": vad_hold_ms,
            }

        # Warmup turn (cold load if models weren't already in RAM)
        warm = await do_voice_turn("ptt_warmup", 160.0)

        # 3 hot PTT runs (simulated 160ms tail)
        for _ in range(3):
            r = await do_voice_turn("ptt", 160.0)
            ptt_runs.append(r)
            prompt_tokens_seen.append(r["promptTokens"])

        # 2 hot Hands-Free runs (simulated 480ms gate hold + 240ms tail = 720ms)
        for _ in range(2):
            r = await do_voice_turn("handsfree", 720.0)
            hf_runs.append(r)
            prompt_tokens_seen.append(r["promptTokens"])

        # Real barge-in interrupt test: trigger long text reply, interrupt right on first audio_delta
        await ws.send(json.dumps({"type": "text", "text": "Tell me a 4 sentence story about traveling to Kyoto by train."}))
        got_audio = False
        t_int_sent = 0.0
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            mt = msg.get("type")
            if mt == "audio_delta" and not got_audio:
                got_audio = True
                t_int_sent = time.perf_counter() * 1000.0
                await ws.send(json.dumps({"type": "interrupt"}))
            elif mt == "interrupted" and got_audio:
                barge_in_ms = round(time.perf_counter() * 1000.0 - t_int_sent, 1)
                break
            elif mt == "turn_complete":
                break

        # Verify 4096-token budget enforcement under huge user message (~5500 words)
        huge_text = " ".join(["travel"] * 5000) + " Please reply with OK."
        await ws.send(json.dumps({"type": "text", "text": huge_text}))
        huge_prompt_tokens = 0
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=45))
            if msg.get("type") == "metrics":
                huge_prompt_tokens = msg.get("promptTokens", 0)
            elif msg.get("type") == "turn_complete":
                break

    return {
        "warmup": warm,
        "pttRuns": ptt_runs,
        "handsFreeRuns": hf_runs,
        "bargeInInterruptAckMs": barge_in_ms,
        "hugeInputPromptTokens": huge_prompt_tokens,
        "tokenBudgetPassed": 0 < huge_prompt_tokens <= 3836,
    }


def run_independent_11_sentence_benchmark() -> dict[str, Any]:
    """
    [REAL M5 HARDWARE] Independent 14-sentence EN+ZH / JA+ZH / Pure-JA (including Japanese Kango!) ASR + Classifier benchmark.
    Strict metric: `exactTargetBridgeRetained` requires the ACTUAL expected Chinese target phrase (`zh_key`)
    to appear in `verbatimTranscript` (NEVER counts generic unrelated Chinese or mere `has_zh` as retention!).
    """
    cases = [
        # 4 EN+ZH (zero overlap with init_prompt)
        ("en_zh", "en", "I forgot to bring my 充电宝.", [("en", "I forgot to bring my"), ("zh", "充电宝")], "充电宝"),
        ("en_zh", "en", "Could you help me 办一下退税？", [("en", "Could you help me"), ("zh", "办一下退税")], "办一下退税"),
        ("en_zh", "en", "My flight was delayed because of 那个暴雨.", [("en", "My flight was delayed because of"), ("zh", "那个暴雨")], "那个暴雨"),
        ("en_zh", "en", "I don't know how to say 性价比 in English.", [("en", "I don't know how to say"), ("zh", "性价比"), ("en", "in English")], "性价比"),
        # 4 JA+ZH (zero overlap with init_prompt)
        ("ja_zh", "ja", "明日、我要去银行办手续。", [("ja", "明日"), ("zh", "我要去银行办手续")], "我要去银行办手续"),
        ("ja_zh", "ja", "この料理、ちょっと 太咸了。", [("ja", "この料理、ちょっと"), ("zh", "太咸了")], "太咸了"),
        ("ja_zh", "ja", "駅まで 怎么走 ですか？", [("ja", "駅まで"), ("zh", "怎么走"), ("ja", "ですか")], "怎么走"),
        ("ja_zh", "ja", "昨日の会議、真的很累 だった。", [("ja", "昨日の会議"), ("zh", "真的很累"), ("ja", "だった")], "真的很累"),
        # 9 Pure JA controls (including shared Japanese Kango 非常/一定/不要 and -的/numeric 目的地/一点/社会的責任!)
        ("pure_ja", "ja", "図書館。", [("ja", "図書館")], ""),
        ("pure_ja", "ja", "東京大学。", [("ja", "東京大学")], ""),
        ("pure_ja", "ja", "今日は銀行で手続きをしました。", [("ja", "今日は銀行で手続きをしました")], ""),
        ("pure_ja", "ja", "非常に便利です。", [("ja", "非常に便利です")], ""),
        ("pure_ja", "ja", "一定の距離を保ってください。", [("ja", "一定の距離を保ってください")], ""),
        ("pure_ja", "ja", "不要な書類を捨てた。", [("ja", "不要な書類を捨てた")], ""),
        ("pure_ja", "ja", "東京駅が目的地です。", [("ja", "東京駅が目的地です")], ""),
        ("pure_ja", "ja", "質問が一点あります。", [("ja", "質問が一点あります")], ""),
        ("pure_ja", "ja", "社会的責任を果たす。", [("ja", "社会的責任を果たす")], ""),
    ]

    results = []
    eval_cases = []
    en_zh_exact = 0
    en_zh_detected = 0
    ja_zh_exact = 0
    ja_zh_detected = 0
    pure_ja_fp = 0
    pure_ja_nonempty = 0

    for group, target_lang, expected, parts, zh_key in cases:
        wav = synth_mixed_wav(parts, sr=16000)
        b64 = base64.b64encode(wav).decode("ascii")
        code, _, data = http_json(
            f"{LOCAL_ENGINE_URL}/asr",
            method="POST",
            body={"audioBase64": b64, "targetLang": target_lang},
            timeout=30.0,
        )
        assert code == 200 and data.get("ok"), f"ASR failed on {expected}: {data}"
        heard = data.get("verbatimTranscript", "")
        has_zh = bool(data.get("hasChineseBridge"))
        segs = data.get("segments", [])
        ev_case = evaluate_asr_case(group, expected, parts, zh_key, heard)
        eval_cases.append(ev_case)
        # STRICT non-gameable metric: exact target Chinese phrase must appear verbatim!
        exact_retained = bool(zh_key and (zh_key in heard))
        if group == "en_zh":
            if exact_retained:
                en_zh_exact += 1
            if has_zh:
                en_zh_detected += 1
        elif group == "ja_zh":
            if exact_retained:
                ja_zh_exact += 1
            if has_zh:
                ja_zh_detected += 1
        elif group == "pure_ja":
            if len(heard.strip()) >= 2:
                pure_ja_nonempty += 1
            if has_zh:
                pure_ja_fp += 1

        results.append({
            "group": group,
            "expected": expected,
            "verbatim": heard,
            "hasChineseBridge": has_zh,
            "exactTargetBridgeRetained": exact_retained if group != "pure_ja" else None,
            "zhMatchTier": ev_case["zhMatchTier"],
            "enContextWER": ev_case["enContextWER"],
            "jaContextCER": ev_case["jaContextCER"],
            "pureJaCER": ev_case["pureJaCER"],
            "errorTypes": ev_case["errorTypes"],
            "falsePositiveZH": has_zh if group == "pure_ja" else None,
            "latencyMs": data.get("latencyMs", 0),
            "segments": [(s["text"], s["lang"], s["uncertain"]) for s in segs],
        })

    ref_integrity = summarize_asr_corpus(eval_cases)
    return {
        "enZhExactCount": en_zh_exact,
        "jaZhExactCount": ja_zh_exact,
        "pureJaFpCount": pure_ja_fp,
        "pureJaNonEmptyCount": pure_ja_nonempty,
        "referenceIntegrity": ref_integrity,
        "enZhExactTargetRetention": f"{en_zh_exact}/4 ({en_zh_exact * 25}%)",
        "enZhAnyBridgeDetected": f"{en_zh_detected}/4 ({en_zh_detected * 25}%)",
        "jaZhExactTargetRetention": f"{ja_zh_exact}/4 ({ja_zh_exact * 25}%)",
        "jaZhAnyBridgeDetected": f"{ja_zh_detected}/4 ({ja_zh_detected * 25}%)",
        "pureJaFalsePositiveRate": f"{pure_ja_fp}/9 ({round(pure_ja_fp / 9 * 100, 1)}%)",
        "cases": results,
    }


async def main() -> int:
    print("=== EchoTalk Phase 2.5 Reproducible Verification Suite ===")
    # Ensure local engine is up
    code, _, health_before = http_json(f"{LOCAL_ENGINE_URL}/health")
    if code != 200 or not health_before.get("running"):
        print(f"ERROR: Local engine not running at {LOCAL_ENGINE_URL}. Run scripts/start-local-engine.sh first.")
        return 1

    swap_before = get_swap_mb()
    pressure_before = get_memory_pressure()

    # Launch isolated Go server with completely blank HOME so user's real config/profile is untouched!
    iso_home = tempfile.mkdtemp(prefix="echotalk-p25-home-")
    iso_port = get_free_port()
    env = os.environ.copy()
    env["HOME"] = iso_home
    go_proc = subprocess.Popen(
        [str(GO_BIN), "--port", str(iso_port), "--no-open"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{iso_port}"

    try:
        # Wait for isolated Go server
        for _ in range(30):
            try:
                c, _, _ = http_json(f"{base_url}/api/settings", timeout=2.0)
                if c == 200:
                    break
            except Exception:
                time.sleep(0.15)

        # Put isolated server into strict offline mode
        _, _, cur_cfg_res = http_json(f"{base_url}/api/settings")
        cfg = cur_cfg_res["settings"]
        cfg["offlineStrict"] = True
        cfg["engine"] = "local"
        cfg["local"]["baseUrl"] = LOCAL_ENGINE_URL
        c_save, _, _ = http_json(f"{base_url}/api/settings", method="POST", body=cfg)
        assert c_save == 200

        # Start dedicated OS-thread TCP outbound monitor BEFORE Stage 1 (covers Go + Python + Chrome & child PIDs!)
        py_pids_out = subprocess.run(["lsof", "-ti", ":3891"], capture_output=True, text=True).stdout.split()
        base_pids = [go_proc.pid] + [int(p) for p in py_pids_out if p.isdigit()]
        net_monitor = IndependentOutboundMonitor(base_pids, interval_sec=0.25)
        net_monitor.set_stage("stage1_browser_cdp")
        net_monitor.start()

        # 1. [BROWSER SIMULATED] Blank profile double-save + Incremental quiz + Multi-tab offline + Offline TTS guard
        print("\n[1/4] Running Headless Chrome CDP Tests (blank drill x2 + incremental quiz + 2-tab offline + TTS guard)...")
        browser_res = await run_browser_cdp_checks(base_url, net_monitor=net_monitor)
        print(json.dumps(browser_res, ensure_ascii=False, indent=2))
        if not browser_res.get("skipped"):
            assert browser_res["drillBlankSaveTwice"]["skillsCount"] == 0, "FAILED: Blank drill polluted profile!"
            assert browser_res["drillBlankSaveTwice"]["compactMemory"] == "", "FAILED: Blank drill polluted mentor memory!"
            assert browser_res["incrementalBlindListeningTwoSaves"]["listeningTotal"] == 2, f"FAILED: Incremental quiz expected 2, got {browser_res['incrementalBlindListeningTwoSaves']}"
            assert browser_res["multiTabOfflineProtection"]["serverOfflineStrict"] is True, f"FAILED: Tab B disabled OfflineStrict! {browser_res['multiTabOfflineProtection']}"
            assert browser_res["multiTabOfflineProtection"]["serverEngine"] == "local", f"FAILED: Tab B changed engine! {browser_res['multiTabOfflineProtection']}"
            assert browser_res["multiTabOfflineProtection"]["serverLevel"] == "advanced"
            assert browser_res["offlineBrowserTTSGuard"]["spokenCount"] == 0, "FAILED: Non-local browser voice was invoked under OfflineStrict!"
            assert browser_res["offlineBrowserTTSGuard"]["out"].get("blockedOffline") is True

        # 2. [REAL M5 HARDWARE] Strict Offline Anti-Leakage + Cross-Drill Binding + Free-Turn Evidence Gate + Truthful TTS
        net_monitor.set_stage("stage2_offline_and_evidence")
        print("\n[2/4] Running Strict Offline Anti-Leakage, Cross-Drill Binding, Free-Turn Evidence Gate & Continuous TCP Audit...")
        c_gem, _, _ = http_json(f"{base_url}/api/models/gemini", method="POST", body={"apiKey": "fake"})
        assert c_gem == 403, f"Expected 403 on /api/models/gemini, got {c_gem}"

        bad_cfg = json.loads(json.dumps(cfg))
        bad_cfg["local"]["baseUrl"] = "http://example.com:3891"
        c_bad, _, _ = http_json(f"{base_url}/api/settings", method="POST", body=bad_cfg)
        assert c_bad == 400, f"Expected 400 on non-loopback local.baseUrl, got {c_bad}"

        # P0-2 Real Praat Cross-Drill Rejection: analyze Japanese obasan, then try saving under English think/sink!
        ja_wav = synth_mixed_wav([("ja", "おばさん")])
        c_ac, _, ac_res = http_json(
            f"{base_url}/api/acoustic/analyze",
            method="POST",
            body={
                "userAudioBase64": base64.b64encode(ja_wav).decode("ascii"),
                "refText": "おばあさん",
                "targetText": "おばあさん",
                "lang": "ja",
                "drillId": "ja_long_vowel",
                "skill": "日语长短音拍长",
                "recordingId": "rec_ja_real_1",
                "drillCategory": "prosody",
            },
            timeout=30.0,
        )
        assert c_ac == 200 and ac_res.get("report", {}).get("evaluationId"), f"Acoustic analyze failed: {ac_res}"
        ja_eval_id = ac_res["report"]["evaluationId"]
        c_cross, _, cross_res = http_json(
            f"{base_url}/api/profile/drill",
            method="POST",
            body={
                "drillId": "en_th_s",
                "recordingId": "rec_ja_real_1",
                "lang": "en",
                "skill": "英语咬舌音 /θ/ vs /s/",
                "example": "think",
                "evaluationId": ja_eval_id,
                "speakingStatus": "review_suggested",
            },
        )
        assert c_cross == 200 and cross_res.get("recordedSpeaking") is False, f"Cross-drill eval was NOT rejected: {cross_res}"

        # P0-3 Real M5 Free-Conversation Audio Turn: Praat has no ref (insufficient_evidence) -> MUST NOT pollute PronunciationSkills!
        en_free_wav = synth_mixed_wav([("en", "I think this trip is wonderful.")])
        c_turn, _, turn_res = http_json(
            f"{base_url}/api/coach/turn",
            method="POST",
            body={
                "audioBase64": base64.b64encode(en_free_wav).decode("ascii"),
                "audioMime": "audio/wav",
                "targetLang": "en",
                "level": "intermediate",
            },
            timeout=65.0,
        )
        assert c_turn == 200 and turn_res.get("result", {}).get("evidenceLevel") == "L1", f"Expected L1 on unreferenced local audio turn, got {turn_res}"
        _, _, prof_after_turn = http_json(f"{base_url}/api/profile")
        assert len(prof_after_turn.get("profile", {}).get("pronunciationSkills") or []) == 0, f"Free turn polluted profile: {prof_after_turn}"

        # P1-3 Reflection 1800 maxTokens strict 4096 total budget check on real Qwen3 tokenizer!
        huge_ref_prompt = "SCENARIO_TOP " + (" ".join(["utterance"] * 4200)) + ' RETURN_JSON: {"title":"ok"}'
        c_chat, _, chat_res = http_json(
            f"{LOCAL_ENGINE_URL}/chat/json",
            method="POST",
            body={
                "task": "reflection",
                "systemPrompt": "Return JSON only: {\"title\":\"ok\"}",
                "prompt": huge_ref_prompt,
                "maxTokens": 1800,
                "temperature": 0.1,
            },
            timeout=65.0,
        )
        assert c_chat == 200, f"Reflection budget check failed: {chat_res}"
        ref_prompt_toks = int(chat_res.get("promptTokens") or 0)
        assert 0 < ref_prompt_toks and (ref_prompt_toks + 1800) <= 4096, f"Reflection exceeded 4096 total tokens: prompt={ref_prompt_toks} + 1800 > 4096!"

        # Try sneaking online settings into /api/test-engine while server saved OfflineStrict=true
        sneaky_cfg = json.loads(json.dumps(cfg))
        sneaky_cfg["offlineStrict"] = False
        sneaky_cfg["engine"] = "gemini"
        c_test, _, test_res = http_json(f"{base_url}/api/test-engine", method="POST", body={"settings": sneaky_cfg}, timeout=65.0)
        assert c_test == 200 and str(test_res.get("engineUsed", "")).startswith(("local:", "local-")), f"/api/test-engine escaped offline: {test_res}"

        # Truthful TTS Backend headers
        c_en, h_en, b_en = http_bytes(f"{base_url}/api/tts?lang=en&text=" + urllib.parse.quote("I think this ship is great."))
        c_ja, h_ja, b_ja = http_bytes(f"{base_url}/api/tts?lang=ja&text=" + urllib.parse.quote("今日は図書館に行きました。"))
        tts_src_en = h_en.get("X-EchoTalk-TTS-Source") or h_en.get("X-Echotalk-Tts-Source", "")
        tts_src_ja = h_ja.get("X-EchoTalk-TTS-Source") or h_ja.get("X-Echotalk-Tts-Source", "")
        assert c_en == 200 and len(b_en) > 1000 and tts_src_en == "local-kokoro", f"Unexpected EN TTS: {c_en} {tts_src_en}"
        assert c_ja == 200 and len(b_ja) > 1000 and tts_src_ja == "local-macos-say", f"Unexpected JA TTS: {c_ja} {tts_src_ja}"

        # 3. [REAL M5 HARDWARE] Independent 17-Sentence Code-Switch & Japanese Kango Benchmark
        net_monitor.set_stage("stage3_asr_benchmark")
        print("\n[3/4] Running Independent 17-Sentence EN+ZH / JA+ZH / 9 Pure-JA (incl. Kango & -的) Benchmark on M5 mlx-whisper...")
        bench_res = run_independent_11_sentence_benchmark()
        print(json.dumps(bench_res, ensure_ascii=False, indent=2))
        assert bench_res["pureJaFpCount"] == 0, f"Pure JA Kango false positive! {bench_res['pureJaFalsePositiveRate']}"
        # Minimum non-zero ASR retention assertions so empty/broken ASR outputs IMMEDIATELY FAIL!
        assert bench_res["pureJaNonEmptyCount"] == 9, f"Empty ASR output on pure JA controls: {bench_res['pureJaNonEmptyCount']}/9"
        assert bench_res["enZhExactCount"] >= 2, f"EN+ZH exact target retention fell below minimum floor (2/4): {bench_res['enZhExactTargetRetention']}"
        assert bench_res["jaZhExactCount"] >= 1, f"JA+ZH exact target retention fell below baseline floor (1/4): {bench_res['jaZhExactTargetRetention']}"
        assert bench_res["referenceIntegrity"]["integrityGatePassed"], f"ASR reference WER/CER integrity gate failed: {bench_res['referenceIntegrity']}"

        # 4. [REAL M5 HARDWARE] Live WS T0->T6 Latency (PTT + Hands-Free) + Barge-In + 4K Token Cap + Memory/Swap
        net_monitor.set_stage("stage4_live_ws")
        print("\n[4/4] Running Live WS T0->T6 Latency, Barge-In & 4096-Token Budget Benchmark on M5...")
        live_res = await run_live_ws_benchmarks(iso_port)
        assert live_res["tokenBudgetPassed"], f"4096-token cap failed: {live_res['hugeInputPromptTokens']}"

        net_stats = net_monitor.stop()
        offline_summary = {
            "geminiModelsBlocked403": c_gem == 403,
            "nonLoopbackUrlBlocked400": c_bad == 400,
            "crossDrillMismatchRejected": cross_res.get("speakingReason"),
            "freeTurnEvidenceLevel": turn_res.get("result", {}).get("evidenceLevel"),
            "reflection1800TotalTokens": ref_prompt_toks + 1800,
            "testEngineForcedLocal": test_res.get("engineUsed"),
            "enTtsBackendHeader": tts_src_en,
            "jaTtsBackendHeader": tts_src_ja,
            "outboundMonitor": net_stats,
        }
        print("\n[Offline & Evidence Summary]")
        print(json.dumps(offline_summary, ensure_ascii=False, indent=2))
        assert net_stats["nonLoopbackOutboundSockets"] == [], f"Detected non-loopback outbound sockets during run: {net_stats['nonLoopbackOutboundSockets']}"

        _, _, health_after = http_json(f"{LOCAL_ENGINE_URL}/health")
        swap_after = get_swap_mb()
        pressure_after = get_memory_pressure()

        final_report = {
            "liveBenchmark": live_res,
            "memoryAndSwap": {
                "healthBefore": health_before.get("memoryMb"),
                "healthAfter": health_after.get("memoryMb"),
                "swapBefore": swap_before,
                "swapAfter": swap_after,
                "swapDeltaMb": round(swap_after["usedMb"] - swap_before["usedMb"], 2),
                "memoryPressureBefore": pressure_before,
                "memoryPressureAfter": pressure_after,
            },
        }
        print(json.dumps(final_report, ensure_ascii=False, indent=2))
        print("\n✅ ALL PHASE 2.5 AUTOMATED ASSERTIONS PASSED!")
        return 0
    finally:
        go_proc.terminate()
        try:
            go_proc.wait(timeout=3)
        except Exception:
            go_proc.kill()
        shutil.rmtree(iso_home, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
