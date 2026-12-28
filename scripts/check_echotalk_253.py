#!/usr/bin/env python3
"""
EchoTalk Phase 2.5.3 Deterministic Browser Lifecycle & Credential Regression Suite
Reproduces BEFORE fixing and verifies AFTER fixing (using controllable Promises/events, zero flaky sleep-guessing):

  1. [P0-1 Browser A] speakTTS hits NotAllowedError -> WebAudio fetch pending -> OfflineStrict enabled -> fetch 503 -> MUST NOT call speechSynthesis.speak.
  2. [P0-1 Browser B] speakTTS WebAudio fetch pending -> stopTTS() called -> fetch resolves valid WAV -> MUST NOT start AudioBufferSource.
  3. [P0-2 Browser A] Live session hangs up while getUserMedia is still pending -> late MediaStream MUST be immediately stopped (readyState == 'ended', 0 PCM).
  4. [P0-2 Browser B] Tab A waiting for Live WS 'ready' -> Tab B switches mode to 'turn' -> late 'ready' arrives -> MUST NOT start microphone (0 live tracks, 0 PCM).
  5. [P0-2 Browser C] Quick hangup + redial while Call #1 getUserMedia is pending -> late stream1 stopped without disrupting Call #2's active stream2.
  6. [P1-1 Browser] Tab A & Tab B open Settings -> Tab A deletes Gemini API Key -> Tab B changes English accent & clicks Save -> deleted key MUST NOT be resurrected.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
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
GO_BIN = ROOT / "dist" / "echotalk"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sync_http_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 15.0) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return resp.status, json.loads(raw) if raw.startswith(("{", "[")) else {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace").strip()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


async def http_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 15.0) -> tuple[int, Any]:
    return await asyncio.to_thread(_sync_http_json, url, method, body, timeout)


def make_clean_fake_mic_wav(path: str, dur_sec: float = 5.0, sr: int = 48000) -> None:
    n = int(dur_sec * sr)
    t = np.linspace(0.0, dur_sec, n, endpoint=False)
    sig = (0.3 * np.sin(2.0 * math.pi * 220.0 * t) * 32767).astype(np.int16)
    stereo = np.column_stack([sig, sig]).flatten()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def make_valid_wav_bytes() -> list[int]:
    sr = 24000
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
    pcm = (0.2 * np.sin(2.0 * math.pi * 440.0 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, subtype="PCM_16", format="WAV")
    return list(buf.getvalue())


async def start_mock_local_ws(port: int, gate: dict[str, Any]):
    mapp = FastAPI()

    @mapp.get("/health")
    def health():
        return {"running": True, "device": "mock", "state": "idle", "llmModel": "mock", "whisperModel": "mock", "ttsEngine": "local-kokoro", "acousticEngine": "praat"}

    @mapp.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                if msg.get("type") == "setup":
                    if gate.get("hold_ready"):
                        gate["ready_waiting"].set()
                        await gate["release_ready"].wait()
                    await ws.send_json({"type": "ready", "provider": "local", "model": "mock-qwen", "inputSampleRate": 16000, "outputSampleRate": 24000})
                elif msg.get("type") == "audio":
                    gate["ws_audio_pkts"] = gate.get("ws_audio_pkts", 0) + 1
        except WebSocketDisconnect:
            pass

    cfg = uvicorn.Config(mapp, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(cfg)
    task = asyncio.create_task(srv.serve())
    await asyncio.sleep(0.35)
    return srv, task


async def cdp_eval(ws, req_box: list[int], expr: str, await_promise: bool = True) -> Any:
    req_box[0] += 1
    my_id = req_box[0]
    await ws.send(json.dumps({
        "id": my_id,
        "method": "Runtime.evaluate",
        "params": {"expression": expr, "awaitPromise": await_promise, "returnByValue": True},
    }))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("id") == my_id:
            res = msg.get("result", {})
            if "exceptionDetails" in res:
                raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
            return res.get("result", {}).get("value")


async def main() -> int:
    passed: list[str] = []
    failed: list[str] = []

    def check(name: str, ok: bool, detail: str = ""):
        if ok:
            print(f"  ✅ PASS: {name}" + (f" ({detail})" if detail else ""))
            passed.append(name)
        else:
            print(f"  ❌ FAIL: {name}" + (f" -> {detail}" if detail else ""))
            failed.append(f"{name}: {detail}")

    print("=== EchoTalk Phase 2.5.3 Browser Lifecycle & Credential Suite ===")
    mock_port = get_free_port()
    gate: dict[str, Any] = {
        "hold_ready": False,
        "ready_waiting": asyncio.Event(),
        "release_ready": asyncio.Event(),
        "ws_audio_pkts": 0,
    }
    mock_srv, mock_task = await start_mock_local_ws(mock_port, gate)

    iso_home = tempfile.mkdtemp(prefix="echotalk-253-home-")
    fake_wav = os.path.join(iso_home, "fake_mic.wav")
    make_clean_fake_mic_wav(fake_wav)

    go_port = get_free_port()
    env = os.environ.copy()
    env["HOME"] = iso_home
    go_proc = subprocess.Popen([str(GO_BIN), "--port", str(go_port), "--no-open"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base_url = f"http://127.0.0.1:{go_port}"

    cdp_port = get_free_port()
    chrome_dir = tempfile.mkdtemp(prefix="echotalk-253-cdp-")
    chrome_proc = None
    wav_bytes_js = json.dumps(make_valid_wav_bytes())

    try:
        for _ in range(30):
            try:
                c, _ = await http_json(f"{base_url}/api/settings", timeout=2.0)
                if c == 200:
                    break
            except Exception:
                await asyncio.sleep(0.15)

        _, wrap = await http_json(f"{base_url}/api/settings")
        cfg = wrap["settings"]
        cfg["offlineStrict"] = False
        cfg["engine"] = "auto"
        cfg["mode"] = "live"
        cfg["gemini"]["apiKey"] = "TEST_KEY_TO_DELETE_777"
        cfg["local"]["baseUrl"] = f"http://127.0.0.1:{mock_port}"
        c_save, _ = await http_json(f"{base_url}/api/settings", method="POST", body=cfg)
        assert c_save == 200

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
                f"--use-file-for-fake-audio-capture={fake_wav}",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={chrome_dir}",
                base_url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        tab_a_ws = ""
        for _ in range(40):
            try:
                _, targets = await http_json(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0)
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        tab_a_ws = t["webSocketDebuggerUrl"]
                        break
                if tab_a_ws:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.15)
        assert tab_a_ws, "Tab A CDP did not start"

        _, tab_b_info = await http_json(f"http://127.0.0.1:{cdp_port}/json/new?{urllib.parse.quote(base_url, safe=':/')}", method="PUT")
        tab_b_ws = tab_b_info["webSocketDebuggerUrl"]

        async with websockets.connect(tab_a_ws, max_size=8_000_000) as ws_a, websockets.connect(tab_b_ws, max_size=8_000_000) as ws_b:
            box_a = [0]
            box_b = [0]
            await asyncio.sleep(0.8)

            # --- [1. P1-1 Browser Multi-Tab Credential Deletion] ---
            print("\n[Test P1-1 Browser] Tab A deletes Gemini key -> Tab B modifies accent & saves...")
            await cdp_eval(ws_a, box_a, "document.querySelector('[data-view=\"settings\"]')?.click(); true")
            await cdp_eval(ws_b, box_b, "document.querySelector('[data-view=\"settings\"]')?.click(); true")
            await asyncio.sleep(0.3)

            # Tab A clears Gemini key (supports either clear checkbox/btn or clearing input) and saves
            await cdp_eval(ws_a, box_a, """
            (async () => {
              const clr = document.getElementById('chk-clear-gemini-key');
              if (clr) { clr.checked = true; clr.dispatchEvent(new Event('change')); }
              const inp = document.getElementById('set-gemini-key');
              if (inp) inp.value = '';
              document.getElementById('btn-save-settings')?.click();
              await new Promise(r => setTimeout(r, 350));
              return true;
            })()
            """)

            # Tab B changes English accent to 'uk' and clicks Save Settings
            await cdp_eval(ws_b, box_b, """
            (async () => {
              const acc = document.getElementById('set-accent');
              acc.value = 'uk';
              acc.dispatchEvent(new Event('change'));
              document.getElementById('btn-save-settings')?.click();
              await new Promise(r => setTimeout(r, 350));
              return true;
            })()
            """)
            # Inspect raw disk config.json in iso_home to verify server Gemini APIKey is empty!
            disk_cfg_path = Path(iso_home) / "Library" / "Application Support" / "EchoTalk" / "config.json"
            disk_cfg = json.loads(disk_cfg_path.read_text(encoding="utf-8"))
            check(
                "Deleted Gemini API Key is NOT resurrected by Tab B saving accent",
                disk_cfg.get("gemini", {}).get("apiKey", "") == "" and disk_cfg.get("englishAccent") == "uk",
                f"disk_gemini_key_len={len(disk_cfg.get('gemini', {}).get('apiKey', ''))} accent={disk_cfg.get('englishAccent')}",
            )

            # --- [2. P0-1 Browser Case A: In-flight speakTTS + OfflineStrict switch -> 0 speechSynthesis] ---
            print("\n[Test P0-1 Browser A] speakTTS NotAllowedError -> pending WebAudio fetch -> OfflineStrict ON -> 503...")
            p01a = await cdp_eval(ws_a, box_a, """
            (async () => {
              window.EchoAudio.setOfflineStrict(false);
              let synthCalls = 0;
              const origSpeak = window.speechSynthesis.speak.bind(window.speechSynthesis);
              window.speechSynthesis.speak = (u) => { synthCalls++; if (u.onend) u.onend(); };
              const OrigAudio = window.Audio;
              window.Audio = function() {
                return {
                  play: () => Promise.reject(Object.assign(new Error('autoplay blocked'), { name: 'NotAllowedError' })),
                  pause: () => {}
                };
              };
              const origFetch = window.fetch.bind(window);
              let releaseFetch;
              let fetchEnteredResolve;
              const fetchEntered = new Promise(r => { fetchEnteredResolve = r; });
              window.fetch = (url, opts) => {
                if (String(url).startsWith('/api/tts')) {
                  fetchEnteredResolve();
                  return new Promise((resolve) => {
                    releaseFetch = () => resolve(new Response('offline blocked', { status: 503 }));
                  });
                }
                return origFetch(url, opts);
              };
              try {
                const ttsPromise = window.EchoAudio.speakTTS({ text: 'Hello race', lang: 'en' });
                await fetchEntered;
                // User switches OfflineStrict ON while WebAudio fetch is in-flight!
                window.EchoAudio.setOfflineStrict(true);
                releaseFetch();
                const out = await ttsPromise;
                return { out, synthCalls };
              } finally {
                window.Audio = OrigAudio;
                window.fetch = origFetch;
                window.speechSynthesis.speak = origSpeak;
              }
            })()
            """)
            check("P0-1 Browser A: 0 speechSynthesis calls after OfflineStrict turned ON mid-TTS", p01a.get("synthCalls") == 0, f"res={p01a}")

            # --- [3. P0-1 Browser Case B: stopTTS() while WebAudio fetch pending -> valid WAV arrives -> 0 start()] ---
            print("\n[Test P0-1 Browser B] speakTTS WebAudio fetch pending -> stopTTS() -> valid WAV arrives...")
            p01b = await cdp_eval(ws_a, box_a, f"""
            (async () => {{
              window.EchoAudio.setOfflineStrict(true);
              const wavBytes = new Uint8Array({wav_bytes_js}).buffer;
              const OrigAudio = window.Audio;
              window.Audio = function() {{
                return {{
                  play: () => Promise.reject(Object.assign(new Error('autoplay blocked'), {{ name: 'NotAllowedError' }})),
                  pause: () => {{}}
                }};
              }};
              const origFetch = window.fetch.bind(window);
              let releaseFetch;
              let fetchEnteredResolve;
              const fetchEntered = new Promise(r => {{ fetchEnteredResolve = r; }});
              window.fetch = (url, opts) => {{
                if (String(url).startsWith('/api/tts')) {{
                  fetchEnteredResolve();
                  return new Promise((resolve) => {{
                    releaseFetch = () => resolve(new Response(wavBytes.slice(0), {{ status: 200, headers: {{ 'Content-Type': 'audio/wav' }} }}));
                  }});
                }}
                return origFetch(url, opts);
              }};
              let bufferStarts = 0;
              const origStart = AudioBufferSourceNode.prototype.start;
              AudioBufferSourceNode.prototype.start = function(...args) {{
                bufferStarts++;
                return origStart.apply(this, args);
              }};
              try {{
                const p = window.EchoAudio.speakTTS({{ text: 'Stop race', lang: 'en' }});
                await fetchEntered;
                window.EchoAudio.stopTTS();
                releaseFetch();
                await p;
                await new Promise(r => setTimeout(r, 150));
                return {{ bufferStarts }};
              }} finally {{
                window.Audio = OrigAudio;
                window.fetch = origFetch;
                AudioBufferSourceNode.prototype.start = origStart;
              }}
            }})()
            """)
            check("P0-1 Browser B: 0 AudioBufferSource starts after stopTTS()", p01b.get("bufferStarts") == 0, f"res={p01b}")

            # Switch server cleanly to local live mode for P0-2 tests
            await http_json(f"{base_url}/api/settings/offline", method="POST", body={"offlineStrict": True})
            await cdp_eval(ws_a, box_a, "document.querySelector('[data-view=\"chat\"]')?.click(); document.querySelector('#mode-pills [data-mode=\"live\"]')?.click(); true")
            await asyncio.sleep(0.25)

            # --- [4. P0-2 Browser Case A: Hangup while getUserMedia is pending -> late stream immediately ended] ---
            print("\n[Test P0-2 Browser A] Hangup before getUserMedia resolves -> late MediaStream must be ended...")
            p02a = await cdp_eval(ws_a, box_a, """
            (async () => {
              const origGUM = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
              let gumEnteredResolve;
              const gumEntered = new Promise(r => { gumEnteredResolve = r; });
              let releaseGUM;
              let capturedStream = null;
              navigator.mediaDevices.getUserMedia = async (constraints) => {
                const realStream = await origGUM(constraints);
                capturedStream = realStream;
                gumEnteredResolve();
                await new Promise(r => { releaseGUM = r; });
                return realStream;
              };
              try {
                // Click voice orb to start Live call (WS ready arrives -> enters getUserMedia)
                document.getElementById('btn-voice-main').click();
                await gumEntered;
                // User hangs up BEFORE getUserMedia resolves!
                document.getElementById('btn-voice-main').click();
                releaseGUM();
                await new Promise(r => setTimeout(r, 400));
                const states = capturedStream ? capturedStream.getTracks().map(t => t.readyState) : [];
                return { states };
              } finally {
                navigator.mediaDevices.getUserMedia = origGUM;
              }
            })()
            """)
            states_a = p02a.get("states") or []
            check(
                "P0-2 Browser A: Late getUserMedia tracks ended immediately after hangup",
                len(states_a) > 0 and all(s == "ended" for s in states_a),
                f"trackStates={states_a}",
            )

            # --- [5. P0-2 Browser Case B: Tab A waiting for WS ready -> Tab B switches to 'turn' -> ready arrives] ---
            print("\n[Test P0-2 Browser B] Tab A waiting for WS ready -> Tab B switches mode to 'turn' -> ready arrives...")
            gate["hold_ready"] = True
            gate["ready_waiting"] = asyncio.Event()
            gate["release_ready"] = asyncio.Event()
            gate["ws_audio_pkts"] = 0

            await cdp_eval(ws_a, box_a, """
            (() => {
              window.__p02bStreams = [];
              const origGUM = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
              window.__origGUM2 = origGUM;
              navigator.mediaDevices.getUserMedia = async (c) => {
                const s = await origGUM(c);
                window.__p02bStreams.push(s);
                return s;
              };
              document.querySelector('#mode-pills [data-mode="live"]')?.click();
              document.getElementById('btn-voice-main').click();
              return true;
            })()
            """, await_promise=False)

            await asyncio.wait_for(gate["ready_waiting"].wait(), timeout=5.0)
            # Tab B switches mode to 'turn' while Tab A's WS hasn't received 'ready' yet!
            await cdp_eval(ws_b, box_b, """
            (async () => {
              document.querySelector('[data-view="chat"]')?.click();
              document.querySelector('#mode-pills [data-mode="turn"]')?.click();
              await new Promise(r => setTimeout(r, 350));
              return true;
            })()
            """)
            # Now release delayed 'ready' frame to Tab A!
            gate["hold_ready"] = False
            gate["release_ready"].set()
            await asyncio.sleep(0.6)

            p02b = await cdp_eval(ws_a, box_a, """
            (() => {
              navigator.mediaDevices.getUserMedia = window.__origGUM2;
              const liveTracks = (window.__p02bStreams || []).flatMap(s => s.getTracks()).filter(t => t.readyState === 'live').length;
              return { gumCalls: (window.__p02bStreams || []).length, liveTracks };
            })()
            """)
            check(
                "P0-2 Browser B: Stale WS ready after mode switch opens 0 live mic tracks",
                p02b.get("liveTracks") == 0 and gate["ws_audio_pkts"] == 0,
                f"p02b={p02b} ws_pkts={gate['ws_audio_pkts']}",
            )

            # --- [6. P0-2 Browser Case C: Quick hangup + redial does not kill new call's mic when old GUM finishes late] ---
            print("\n[Test P0-2 Browser C] Quick hangup + redial while Call #1 getUserMedia is pending...")
            p02c = await cdp_eval(ws_a, box_a, """
            (async () => {
              document.querySelector('#mode-pills [data-mode="live"]')?.click();
              await new Promise(r => setTimeout(r, 150));
              const origGUM = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
              let callIdx = 0;
              let firstEnteredResolve;
              const firstEntered = new Promise(r => { firstEnteredResolve = r; });
              let releaseFirst;
              let stream1 = null, stream2 = null;
              navigator.mediaDevices.getUserMedia = async (c) => {
                callIdx++;
                const myIdx = callIdx;
                const s = await origGUM(c);
                if (myIdx === 1) {
                  stream1 = s;
                  firstEnteredResolve();
                  await new Promise(r => { releaseFirst = r; });
                  return s;
                }
                stream2 = s;
                return s;
              };
              try {
                // Start Call #1 -> blocks in getUserMedia #1
                document.getElementById('btn-voice-main').click();
                await firstEntered;
                // Hang up Call #1
                document.getElementById('btn-voice-main').click();
                await new Promise(r => setTimeout(r, 100));
                // Redial Call #2 immediately -> acquires stream2
                document.getElementById('btn-voice-main').click();
                for (let i = 0; i < 20 && !stream2; i++) await new Promise(r => setTimeout(r, 50));
                // Now Call #1's late getUserMedia resolves!
                releaseFirst();
                await new Promise(r => setTimeout(r, 350));
                const s1States = stream1 ? stream1.getTracks().map(t => t.readyState) : [];
                const s2States = stream2 ? stream2.getTracks().map(t => t.readyState) : [];
                // Cleanly hang up Call #2
                document.getElementById('btn-voice-main').click();
                return { s1States, s2States };
              } finally {
                navigator.mediaDevices.getUserMedia = origGUM;
              }
            })()
            """)
            s1_st = p02c.get("s1States") or []
            s2_st = p02c.get("s2States") or []
            check(
                "P0-2 Browser C: Late Call #1 stream ended while Call #2 stream stays live",
                len(s1_st) > 0 and all(s == "ended" for s in s1_st) and len(s2_st) > 0 and all(s == "live" for s in s2_st),
                f"s1={s1_st} s2={s2_st}",
            )

    finally:
        if chrome_proc:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=4)
            except Exception:
                chrome_proc.kill()
        go_proc.terminate()
        try:
            go_proc.wait(timeout=4)
        except Exception:
            go_proc.kill()
        mock_srv.should_exit = True
        try:
            await asyncio.wait_for(mock_task, timeout=3.0)
        except Exception:
            pass
        shutil.rmtree(iso_home, ignore_errors=True)
        shutil.rmtree(chrome_dir, ignore_errors=True)

    print(f"\n=== PHASE 2.5.3 SUMMARY: {len(passed)} passed, {len(failed)} failed ===")
    if failed:
        for f in failed:
            print("  FAIL ->", f)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
