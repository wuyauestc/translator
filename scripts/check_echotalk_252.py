#!/usr/bin/env python3
"""
EchoTalk Phase 2.5.2 Independent Regression Reproduction & Verification Script
Reproduces ALL 7 issues identified in the independent review of commit c8e5885 BEFORE fixing,
and verifies all 7 pass WITHOUT modifying a single assertion AFTER fixing:

  [P0-1] Tab A in hands-free Live call -> Tab B switches to Turn mode -> Tab A hides End Call button while mic keeps streaming audio packets!
  [P0-2] API Key leaked into browser persistent localStorage (`echotalk_settings_sync_evt`) upon preference change.
  [P0-3] Call #1 interrupts turn 1 (`lt_1`), hangs up, reconnects Call #2 -> Call #2's first AI reply (`lt_1`) is silently dropped!
  [P1-1] Same-word double recording race in Drills Studio: slow 1st analysis (`review_suggested`) overwrites fast 2nd analysis (`clear`).
  [P1-2] Unreviewed legacy L3 error revived into mentor memory (`1/2`) when user practices the same skill cleanly (`clear`).
  [P1-3] Shadowing target `think` passes (`passed=true`) when ASR hears `sink` or empty `""`.
  [P1-4] Pure Japanese Kango/de compounds (`東京駅が目的地です。`, `質問が一点あります。`, `社会的責任を果たす。`) falsely classified as Chinese.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "local-engine"))
GO_BIN = ROOT / "dist" / "echotalk"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sync_http_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 20.0) -> tuple[int, dict, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return resp.status, dict(resp.headers), json.loads(raw) if raw.startswith(("{", "[")) else {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, dict(e.headers), parsed


async def http_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 20.0) -> tuple[int, dict, Any]:
    return await asyncio.to_thread(_sync_http_json, url, method, body, timeout)


def make_clean_fake_mic_wav(path: str, dur_sec: float = 6.0, sr: int = 48000) -> None:
    """Create a clean 44-byte RIFF 48kHz stereo WAV speech-like signal for Chrome --use-file-for-fake-audio-capture."""
    n = int(dur_sec * sr)
    t = np.linspace(0.0, dur_sec, n, endpoint=False)
    sig = (0.35 * np.sin(2.0 * math.pi * 210.0 * t) * (0.6 + 0.4 * np.sin(2.0 * math.pi * 3.0 * t)) * 32767).astype(np.int16)
    stereo = np.column_stack([sig, sig]).flatten()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def make_16k_wav_b64(freq: float = 210.0, dur_sec: float = 0.8) -> str:
    sr = 16000
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False)
    sig = (0.35 * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, subtype="PCM_16", format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def start_mock_local_engine(port: int, state: dict[str, Any]):
    """Mock local engine using FastAPI + Uvicorn simulating live WS, slow/fast Praat, and ASR."""
    mapp = FastAPI()

    @mapp.get("/health")
    def health():
        return {"running": True, "device": "mock", "llmModel": "mock", "ttsEngine": "local-kokoro", "acousticEngine": "praat"}

    @mapp.post("/asr")
    async def mock_asr(payload: dict):
        return {
            "ok": True,
            "verbatimTranscript": state.get("asr_heard", "sink"),
            "detectedLang": "en",
            "hasChineseBridge": False,
            "segments": [],
            "latencyMs": 10,
        }

    @mapp.post("/acoustic/analyze")
    async def mock_acoustic(payload: dict):
        call_no = state["acoustic_calls"]
        state["acoustic_calls"] += 1
        # For P1-1 same-word double-record race: call #0 sleeps 1.6s & returns review_suggested; call #1 returns immediately & clear!
        if state.get("race_mode"):
            if call_no == 0:
                await asyncio.sleep(1.6)
                verdict = "review_suggested"
            else:
                await asyncio.sleep(0.08)
                verdict = "clear"
        else:
            verdict = "clear"
        return {
            "ok": True,
            "report": {
                "available": True,
                "evidenceLevel": "L3",
                "verdict": verdict,
                "durationMs": 780,
                "refDurationMs": 780,
                "durationRatio": 1.0,
                "medianF0Hz": 205.0,
                "pitchRangeSt": 4.5,
                "quality": {"ok": True, "snrDb": 25.0, "clipped": False, "durationMs": 780, "voicedRatio": 0.8},
                "pitchAnalysis": {"verdict": verdict, "summary": f"mock {verdict}"},
                "durationAnalysis": {"verdict": verdict, "durationMs": 780, "refDurationMs": 780, "durationRatio": 1.0, "summary": "ok"},
                "phonemeStatus": "prosody_only",
                "userCurve": [{"t": 0.0, "st": 0.0, "rms": 0.5}, {"t": 0.7, "st": -1.0, "rms": 0.5}],
                "refCurve": [{"t": 0.0, "st": 0.0, "rms": 0.5}, {"t": 0.7, "st": -1.0, "rms": 0.5}],
                "observations": [f"mock {verdict}"],
            },
        }

    @mapp.websocket("/ws/live")
    async def mock_ws_live(ws: WebSocket):
        await ws.accept()
        state["ws_connections"] += 1
        conn_idx = state["ws_connections"]
        # Mirrors local-engine/server.py per-connection turn counter!
        turn_seq = 0
        # Use a tiny PCM beep for audio_delta
        beep = base64.b64encode((np.sin(np.linspace(0, 40, 2400)) * 8000).astype(np.int16).tobytes()).decode("ascii")
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                mt = msg.get("type")
                if mt == "setup":
                    await ws.send_json({"type": "ready", "provider": "local", "model": "mock-qwen", "inputSampleRate": 16000, "outputSampleRate": 24000})
                elif mt == "audio":
                    state["audio_packets_received"] += 1
                elif mt == "interrupt":
                    await ws.send_json({"type": "interrupted", "interruptedTurnId": f"lt_{turn_seq}" if not state.get("use_real_ws") else ""})
                elif mt in ("end_turn", "text"):
                    turn_seq += 1
                    tid = f"lt_{turn_seq}"
                    await ws.send_json({"type": "ai_transcript", "turnId": tid, "text": f"Reply_{conn_idx}_{turn_seq}", "delta": True})
                    await ws.send_json({"type": "audio_delta", "turnId": tid, "data": beep, "sampleRate": 24000})
                    await ws.send_json({"type": "turn_complete", "turnId": tid})
        except WebSocketDisconnect:
            pass

    cfg = uvicorn.Config(mapp, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(cfg)
    task = asyncio.create_task(srv.serve())
    await asyncio.sleep(0.4)
    return srv, task


async def cdp_call(ws, req_id_box: list[int], method: str, params: dict | None = None):
    req_id_box[0] += 1
    my_id = req_id_box[0]
    await ws.send(json.dumps({"id": my_id, "method": method, "params": params or {}}))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("id") == my_id:
            return msg.get("result", {})


async def main() -> int:
    failures: list[str] = []
    passed: list[str] = []

    def check(name: str, cond: bool, detail: str = ""):
        if cond:
            print(f"  ✅ PASS: {name}" + (f" ({detail})" if detail else ""))
            passed.append(name)
        else:
            print(f"  ❌ FAIL: {name}" + (f" -> {detail}" if detail else ""))
            failures.append(f"{name}: {detail}")

    print("=== EchoTalk Phase 2.5.2 Regression Suite ===")

    # --- [P1-4] Pure Japanese Kango / '的' compound false positives ---
    print("\n[Test P1-4] Pure Japanese '的' / '一点' sentences must NOT false-positive as Chinese...")
    from server import has_chinese_bridge, split_and_classify_utterance

    for ja_sent in ["東京駅が目的地です。", "質問が一点あります。", "社会的責任を果たす。"]:
        spans = split_and_classify_utterance(ja_sent, 2.0, "ja")
        zh_spans = [s for s in spans if s["lang"] in ("zh", "mixed")]
        fp = has_chinese_bridge(ja_sent, "ja") or len(zh_spans) > 0
        check(f"Pure JA control '{ja_sent}'", not fp, f"has_zh={fp} spans={spans}")

    # Start mock local engine + isolated Go server
    mock_port = get_free_port()
    state: dict[str, Any] = {"acoustic_calls": 0, "ws_connections": 0, "audio_packets_received": 0, "race_mode": False, "asr_heard": "sink"}
    mock_srv, mock_task = await start_mock_local_engine(mock_port, state)

    iso_home = tempfile.mkdtemp(prefix="echotalk-252-home-")
    fake_mic_wav = os.path.join(iso_home, "fake_mic.wav")
    make_clean_fake_mic_wav(fake_mic_wav)

    # Pre-seed an unreviewed legacy L3 error in profile.json BEFORE starting Go server (for P1-2)!
    app_dir = Path(iso_home) / "Library" / "Application Support" / "EchoTalk"
    app_dir.mkdir(parents=True, exist_ok=True)
    legacy_profile = {
        "pronunciationSkills": [
            {
                "id": "pr_legacy_1",
                "lang": "ja",
                "skill": "日语长短音拍长",
                "target": "日语长短音拍长",
                "observedIssue": "old unverified alpha bug",
                "opportunities": 1,
                "suspectedErrors": 1,
                "confirmedSessions": 1,
                "lastSessionKey": "2026-12-27",
                "lastEvalId": "",
                "confidence": 0.65,
                "evidenceLevel": "L3",
                "status": "practicing",
                "examples": ["おばあさん"],
                "updatedAt": 1700000000000,
            }
        ],
        "codeSwitchTargets": [],
        "phrasingHabits": [],
        "drillStats": {},
    }
    (app_dir / "profile.json").write_text(json.dumps(legacy_profile), encoding="utf-8")

    go_port = get_free_port()
    env = os.environ.copy()
    env["HOME"] = iso_home
    go_proc = subprocess.Popen([str(GO_BIN), "--port", str(go_port), "--no-open"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base_url = f"http://127.0.0.1:{go_port}"

    cdp_port = get_free_port()
    chrome_data = tempfile.mkdtemp(prefix="echotalk-252-cdp-")
    chrome_proc = None

    try:
        for _ in range(30):
            try:
                c, _, _ = await http_json(f"{base_url}/api/settings", timeout=2.0)
                if c == 200:
                    break
            except Exception:
                await asyncio.sleep(0.15)

        # Configure isolated Go server with a fake API key marker + local engine URL + live mode
        _, _, cfg_wrap = await http_json(f"{base_url}/api/settings")
        cfg = cfg_wrap["settings"]
        SECRET_MARKER = "FAKE_SECRET_KEY_MARKER_DO_NOT_STORE_9988"
        cfg["gemini"]["apiKey"] = SECRET_MARKER
        cfg["offlineStrict"] = True
        cfg["engine"] = "local"
        cfg["mode"] = "live"
        cfg["local"]["baseUrl"] = f"http://127.0.0.1:{mock_port}"
        c_s, _, _ = await http_json(f"{base_url}/api/settings", method="POST", body=cfg)
        assert c_s == 200

        # --- [P1-2] Unreviewed legacy L3 error MUST NOT revive into mentor memory when user practices same skill cleanly ---
        print("\n[Test P1-2] Unreviewed legacy L3 error isolation on new clean practice...")
        c_ac, _, ac_wrap = await http_json(
            f"{base_url}/api/acoustic/analyze",
            method="POST",
            body={
                "userAudioBase64": make_16k_wav_b64(),
                "refText": "おばあさん",
                "targetText": "おばあさん",
                "lang": "ja",
                "drillId": "ja_long_vowel",
                "skill": "日语长短音拍长",
                "recordingId": "rec_p12",
                "drillCategory": "prosody",
            },
        )
        eval_p12 = ac_wrap["report"]["evaluationId"]
        await http_json(
            f"{base_url}/api/profile/drill",
            method="POST",
            body={
                "drillId": "ja_long_vowel",
                "recordingId": "rec_p12",
                "lang": "ja",
                "skill": "日语长短音拍长",
                "example": "おばあさん",
                "evaluationId": eval_p12,
                "speakingStatus": "clear",
            },
        )
        _, _, prof_p12 = await http_json(f"{base_url}/api/profile?lang=ja")
        mem_ja = prof_p12.get("compactMemory", "")
        check("Unreviewed legacy error stays out of mentor memory after clean practice", "日语长短音拍长" not in mem_ja, f"compactMemory={mem_ja!r}")

        # --- [P1-3] Shadowing 'think' MUST NOT pass when ASR hears 'sink' or empty '' ---
        print("\n[Test P1-3] Shadowing content match verification ('think' vs 'sink' & '')...")
        state["asr_heard"] = "sink"
        _, _, sh_sink = await http_json(
            f"{base_url}/api/coach/shadow",
            method="POST",
            body={"targetSentence": "think", "targetLang": "en", "audioBase64": make_16k_wav_b64()},
        )
        check("Shadowing 'think' rejected when ASR heard 'sink'", sh_sink.get("result", {}).get("passed") is False, f"result={sh_sink.get('result')}")

        state["asr_heard"] = ""
        _, _, sh_empty = await http_json(
            f"{base_url}/api/coach/shadow",
            method="POST",
            body={"targetSentence": "think", "targetLang": "en", "audioBase64": make_16k_wav_b64(), "transcript": ""},
        )
        check("Shadowing 'think' rejected when ASR heard empty ''", sh_empty.get("result", {}).get("passed") is False, f"result={sh_empty.get('result')}")

        # Launch real Headless Chrome with fake mic for P0-1, P0-2, P0-3, P1-1!
        chrome_proc = subprocess.Popen(
            [
                CHROME_BIN,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--autoplay-policy=no-user-gesture-required",
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={fake_mic_wav}",
                "--disable-features=AudioServiceOutOfProcess",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={chrome_data}",
                "--window-size=1280,820",
                base_url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        tab_a_ws = ""
        for _ in range(40):
            try:
                _, _, targets = await http_json(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0)
                if isinstance(targets, list):
                    for t in targets:
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            tab_a_ws = t["webSocketDebuggerUrl"]
                            break
                if tab_a_ws:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.15)

        _, _, tab_b_info = await http_json(f"http://127.0.0.1:{cdp_port}/json/new?{urllib.parse.quote(base_url, safe=':/')}", method="PUT")
        tab_b_ws = tab_b_info["webSocketDebuggerUrl"]

        async with websockets.connect(tab_a_ws, max_size=8_000_000) as ws_a, websockets.connect(tab_b_ws, max_size=8_000_000) as ws_b:
            id_a, id_b = [0], [0]
            await cdp_call(ws_a, id_a, "Runtime.enable")
            await cdp_call(ws_b, id_b, "Runtime.enable")
            await asyncio.sleep(1.2)

            # Provide deterministic 80ms PCM16 stream to MicCapture in headless Chrome (independent of macOS CoreAudio sink)
            await cdp_call(ws_a, id_a, "Runtime.evaluate", {
                "expression": """(() => {
                  const MP = window.EchoAudio.MicCapture.prototype;
                  MP.start = async function({ targetSampleRate = 16000, onPCM, onRMS } = {}) {
                    this.stop();
                    this.sampleRate = targetSampleRate;
                    this.chunks = [];
                    this.active = true;
                    const frame = new Int16Array(1280);
                    for (let i = 0; i < frame.length; i++) frame[i] = Math.round(Math.sin(i * 0.15) * 9000);
                    const b64 = window.EchoAudio.arrayBufferToBase64(frame.buffer);
                    this._mockTimer = setInterval(() => {
                      if (!this.active) return;
                      this.chunks.push(frame);
                      if (onRMS) onRMS(0.08, { rms: 0.08, peak: 0.3, clipped: 0 });
                      if (onPCM) onPCM(frame, b64, 0.08, { rms: 0.08, peak: 0.3, clipped: 0 });
                    }, 80);
                  };
                  const origStop = MP.stop;
                  MP.stop = function() {
                    if (this._mockTimer) { clearInterval(this._mockTimer); this._mockTimer = null; }
                    return origStop.call(this);
                  };
                })()""",
            })

            # --- [P0-2] Modify learning level in Tab B -> check if API Key leaked into localStorage ---
            print("\n[Test P0-2] Checking browser localStorage for leaked API Key after preference change...")
            await cdp_call(ws_b, id_b, "Runtime.evaluate", {
                "expression": """(async()=>{
                  const sel = document.getElementById('level-select');
                  sel.value = 'advanced';
                  sel.dispatchEvent(new Event('change'));
                  await new Promise(r => setTimeout(r, 400));
                })()""",
                "awaitPromise": True,
            })
            ls_res = await cdp_call(ws_b, id_b, "Runtime.evaluate", {
                "expression": "JSON.stringify(localStorage)",
                "returnByValue": True,
            })
            ls_dump = ls_res.get("result", {}).get("value", "")
            check("No API Key stored in browser localStorage", SECRET_MARKER not in ls_dump, f"secret_found={SECRET_MARKER in ls_dump}")

            # --- [P0-1] Tab A starts hands-free Live call -> Tab B switches to Turn mode -> Tab A MUST NOT silently keep streaming mic! ---
            print("\n[Test P0-1] Tab A hands-free Live call while Tab B switches mode to 'turn'...")
            dbg_a = (await cdp_call(ws_a, id_a, "Runtime.evaluate", {
                "expression": """(async()=>{
                  const ptt = document.getElementById('chk-live-ptt');
                  if (ptt && ptt.checked) ptt.click();
                  document.querySelector('#mode-pills [data-mode="live"]')?.click();
                  await new Promise(r => setTimeout(r, 250));
                  document.getElementById('btn-voice-main')?.click();
                  await new Promise(r => setTimeout(r, 900));
                  return { title: document.getElementById('orb-title')?.textContent, toast: document.getElementById('toast')?.textContent, liveOn: document.getElementById('btn-voice-main')?.classList.contains('live-on') };
                })()""",
                "awaitPromise": True,
                "returnByValue": True,
            })).get("result", {}).get("value", {})
            pkts_during_call = state["audio_packets_received"]
            assert pkts_during_call > 0, f"Expected Tab A to send audio packets during active hands-free Live call: dbg={dbg_a} state={state}"

            # Tab B clicks Turn mode!
            await cdp_call(ws_b, id_b, "Runtime.evaluate", {
                "expression": """(async()=>{
                  document.querySelector('#mode-pills [data-mode="turn"]')?.click();
                  await new Promise(r => setTimeout(r, 400));
                })()""",
                "awaitPromise": True,
            })
            # Check whether Tab A either stopped transmitting audio OR kept its visible End Call UI intact!
            pkts_t0 = state["audio_packets_received"]
            await asyncio.sleep(1.5)
            pkts_delta = state["audio_packets_received"] - pkts_t0
            ui_a = (await cdp_call(ws_a, id_a, "Runtime.evaluate", {
                "expression": "({ hasEndBtn: Boolean(document.getElementById('btn-end-live-top')), liveOnClass: document.getElementById('btn-voice-main')?.classList.contains('live-on'), title: document.getElementById('orb-title')?.textContent })",
                "returnByValue": True,
            })).get("result", {}).get("value", {})
            # Invariant: If End Call button is gone (!hasEndBtn), audio packets sent in 1.5s MUST be 0!
            silent_mic_leak = (not ui_a.get("hasEndBtn")) and (pkts_delta > 0)
            check("No hidden background mic streaming when sibling tab switches mode", not silent_mic_leak, f"ui_a={ui_a}, pkts_in_1.5s={pkts_delta}")

            # Ensure Tab A call is stopped before P0-3
            await cdp_call(ws_a, id_a, "Runtime.evaluate", {
                "expression": "(async()=>{ if (document.getElementById('btn-voice-main')?.classList.contains('live-on')) document.getElementById('btn-voice-main').click(); await new Promise(r=>setTimeout(r, 300)); })()",
                "awaitPromise": True,
            })

            # --- [P0-3] Reconnect after interrupting turn 1 (`lt_1`) MUST NOT drop Call #2's first reply! ---
            print("\n[Test P0-3] Call #1 interrupt turn 1 -> hang up -> Call #2 turn 1 reply must appear...")
            res_p03 = (await cdp_call(ws_a, id_a, "Runtime.evaluate", {
                "expression": """(async()=>{
                  document.querySelector('#mode-pills [data-mode="live"]')?.click();
                  await new Promise(r => setTimeout(r, 200));
                  // Call #1
                  document.getElementById('btn-voice-main').click();
                  await new Promise(r => setTimeout(r, 500));
                  document.getElementById('text-input').value = 'First call hello';
                  document.getElementById('btn-send-text').click();
                  await new Promise(r => setTimeout(r, 250));
                  // Simulate PTT press interrupt on lt_1, then hang up!
                  const ptt = document.getElementById('chk-live-ptt');
                  if (ptt && !ptt.checked) ptt.click();
                  document.dispatchEvent(new KeyboardEvent('keydown', { code: 'Space', bubbles: true }));
                  await new Promise(r => setTimeout(r, 120));
                  document.dispatchEvent(new KeyboardEvent('keyup', { code: 'Space', bubbles: true }));
                  document.getElementById('btn-voice-main').click(); // hang up Call #1
                  await new Promise(r => setTimeout(r, 350));

                  // Call #2
                  document.getElementById('btn-reset-chat').click();
                  await new Promise(r => setTimeout(r, 150));
                  document.getElementById('btn-voice-main').click(); // connect Call #2
                  await new Promise(r => setTimeout(r, 500));
                  document.getElementById('text-input').value = 'Second call first turn';
                  document.getElementById('btn-send-text').click();
                  await new Promise(r => setTimeout(r, 500));
                  const bubbles = [...document.querySelectorAll('.msg.ai .bubble')].map(el => el.textContent);
                  return { bubbles };
                })()""",
                "awaitPromise": True,
                "returnByValue": True,
            })).get("result", {}).get("value", {})
            bubbles_p03 = res_p03.get("bubbles", [])
            has_second_call_turn1 = any("_1" in b and ("Reply_2_1" in b or "Reply_3_1" in b) for b in bubbles_p03)
            check("Reconnected Call #2 turn 1 AI reply is NOT dropped", has_second_call_turn1, f"bubbles={bubbles_p03}")

            # Hang up Call #2
            await cdp_call(ws_a, id_a, "Runtime.evaluate", {
                "expression": "(async()=>{ if (document.getElementById('btn-voice-main')?.classList.contains('live-on')) document.getElementById('btn-voice-main').click(); })()",
                "awaitPromise": True,
            })

            # --- [P1-1] Same-word double recording race: slow Take #1 (review_suggested) MUST NOT overwrite fast Take #2 (clear)! ---
            print("\n[Test P1-1] Same-word double recording async race in Drills Studio...")
            state["acoustic_calls"] = 0
            state["race_mode"] = True
            res_p11 = (await cdp_call(ws_a, id_a, "Runtime.evaluate", {
                "expression": """(async()=>{
                  document.querySelector('[data-view="drills"]')?.click();
                  await new Promise(r => setTimeout(r, 400));
                  const jaItem = [...document.querySelectorAll('.drill-item-btn')].find(b => b.textContent.includes('长音') || b.textContent.includes('日语'));
                  if (jaItem) jaItem.click();
                  await new Promise(r => setTimeout(r, 250));
                  const recBtn = document.getElementById('dr-record-btn');

                  // Take #1: record 350ms -> stop (mock server delays response 1.6s and returns review_suggested)
                  recBtn.click();
                  await new Promise(r => setTimeout(r, 380));
                  recBtn.click();
                  await new Promise(r => setTimeout(r, 150));

                  // Take #2 on SAME word immediately: record 350ms -> stop (mock server returns clear in 80ms!)
                  recBtn.click();
                  await new Promise(r => setTimeout(r, 380));
                  recBtn.click();

                  // Wait 1.8s so Take #1's delayed response arrives AFTER Take #2 already rendered!
                  await new Promise(r => setTimeout(r, 1800));
                  const pillAfter = document.getElementById('dr-speaking-state-pill')?.textContent || '';
                  return { pillAfter };
                })()""",
                "awaitPromise": True,
                "returnByValue": True,
            })).get("result", {}).get("value", {})
            pill_p11 = res_p11.get("pillAfter", "")
            check("Same-word Take #2 (clear) is NOT overwritten by delayed Take #1 (review_suggested)", "未见明显异常" in pill_p11, f"pillAfter={pill_p11!r}")

    finally:
        if chrome_proc:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=3)
            except Exception:
                chrome_proc.kill()
        shutil.rmtree(chrome_data, ignore_errors=True)
        go_proc.terminate()
        try:
            go_proc.wait(timeout=3)
        except Exception:
            go_proc.kill()
        shutil.rmtree(iso_home, ignore_errors=True)
        mock_srv.should_exit = True
        await asyncio.sleep(0.2)
        mock_task.cancel()

    print(f"\n=== SUMMARY: {len(passed)} passed, {len(failures)} failed ===")
    if failures:
        for f in failures:
            print("  FAIL ->", f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
