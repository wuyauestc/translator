#!/usr/bin/env python3
"""
EchoTalk Phase 2.6.1 Real Browser + Go + Python Local-Engine Integration Regression Suite
Verifies P0-2 & P0-3 end-to-end in real Chromium (via CDP) + real Go binary + real local-engine/server.py:

  1. [P0-2 Single ASR] One effective Local Live PTT turn triggers EXACTLY 1 ASR call (not 2!),
     while still running Praat acoustic measurement on raw Track B audio.
  2. [P0-2 Left==Right Consistency] Spoken reply transcript and right-hand coaching card share the exact same transcript.
  3. [P0-2 Multi-Turn Correlation] Back-to-back consecutive Live turns maintain strict 1-ASR-per-turn count
     and never cross-contaminate transcripts across turns.
  4. [P0-2 Sidecar Failure Isolation] A sidecar /chat/json failure does NOT break the active Live voice session
     or block subsequent voice turns.
  5. [P0-2 Independent Shadowing/Turn ASR] Non-live turns (Shadowing / Turn mode without liveTurnId)
     continue executing independent /asr verification.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
import websockets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "local-engine"))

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
    import server as py_server

    passed: list[str] = []
    failed: list[str] = []

    def check(name: str, ok: bool, detail: str = ""):
        if ok:
            print(f"  ✅ PASS: {name}" + (f" ({detail})" if detail else ""))
            passed.append(name)
        else:
            print(f"  ❌ FAIL: {name}" + (f" -> {detail}" if detail else ""))
            failed.append(f"{name}: {detail}")

    print("=== EchoTalk Phase 2.6.1 Single-ASR Live & Sidecar Integration Suite ===")

    entry_ctx: ContextVar[str] = ContextVar("entry", default="/ws/live")

    @py_server.app.middleware("http")
    async def track_http_entry(request, call_next):
        tok = entry_ctx.set(request.url.path)
        try:
            return await call_next(request)
        finally:
            entry_ctx.reset(tok)

    asr_calls: list[dict[str, Any]] = []
    acoustic_calls: list[int] = []
    coach_llm_ShouldFail = [False]
    delayed_coach_target = ["Slow Turn A."]
    scripted_transcripts = [
        "Turn one mixed 早起.",
        "Turn two mixed 外卖.",
        "Turn three mixed 加班.",
        "Turn four sidecar fail test.",
        "Turn mode independent check.",
        "Shadowing independent check.",
        "Merged PTT two-frame pause.",
        "Handsfree bubble 1.",
        "Handsfree bubble 2.",
        "Slow Turn A.",
        "Fast Turn B.",
    ]

    py_server.is_hybrid_available = lambda: True

    def stub_transcribe_16k(wf, lang):
        idx = min(len(asr_calls), len(scripted_transcripts) - 1)
        txt = scripted_transcripts[idx]
        asr_calls.append({
            "callIndex": len(asr_calls) + 1,
            "entry": entry_ctx.get(),
            "samples": int(len(wf)),
            "text": txt,
            "lang": lang,
        })
        return {"ok": True, "text": txt, "route": "stub", "detectedLang": "en"}

    def stub_generate_text(model_name, messages, max_tokens=1200, temperature=0.3, task="coach"):
        if coach_llm_ShouldFail[0]:
            raise RuntimeError("simulated sidecar coach LLM failure")
        prompt_blob = "\n".join(m.get("content", "") for m in messages)
        matched = "unknown"
        for cand in scripted_transcripts:
            if cand in prompt_blob:
                matched = cand
                break
        if task == "coach" and delayed_coach_target[0] and matched == delayed_coach_target[0]:
            time.sleep(2.2)
        payload = json.dumps({
            "userHeard": matched,
            "intendedMeaning": matched,
            "detectedTargetLang": "en",
            "naturalRewrite": matched,
            "naturalRewriteZh": matched,
            "topPriorityFix": matched,
            "pronunciationSummary": "Measured cleanly.",
            "aiReply": f"Got {matched}",
            "aiReplyZh": matched,
        }, ensure_ascii=False)
        return payload, "stub-4b", 12

    def stub_acoustic(user_bytes, ref_bytes=None, lang="en", drill_category="", **kwargs):
        acoustic_calls.append(len(user_bytes))
        return {
            "available": True,
            "verdict": "insufficient_evidence",
            "evidenceLevel": "L3",
            "summary": "Praat pitch contour extracted.",
            "quality": {"ok": True, "durationMs": 800, "voicedRatio": 0.78},
            "medianF0Hz": 182.0,
            "pitchRangeSt": 4.2,
        }

    py_server.hub.hybrid_asr.transcribe_16k = stub_transcribe_16k
    py_server.hub.generate_text = stub_generate_text
    py_server.hub.stream_tokens = lambda *a, **kw: iter(["Sounds great, tell me more."])
    py_server.tts_engine.synthesize_pcm24k_with_meta = lambda *a, **kw: (np.ones(2400, dtype=np.int16), 24000, "stub-kokoro")
    py_server.analyze_acoustic_pair = stub_acoustic

    py_port = get_free_port()
    uv = uvicorn.Server(uvicorn.Config(py_server.app, host="127.0.0.1", port=py_port, log_level="error"))
    t_uv = threading.Thread(target=uv.run, daemon=True)
    t_uv.start()
    py_base = f"http://127.0.0.1:{py_port}"

    for _ in range(50):
        try:
            c, _ = await http_json(f"{py_base}/health", timeout=2.0)
            if c == 200:
                break
        except Exception:
            await asyncio.sleep(0.1)

    iso_home = tempfile.mkdtemp(prefix="echotalk-261-home-")
    go_port = get_free_port()
    env = os.environ.copy()
    env["HOME"] = iso_home
    env["XDG_CONFIG_HOME"] = iso_home
    go_proc = subprocess.Popen([str(GO_BIN), "--port", str(go_port), "--no-open"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    app_url = f"http://127.0.0.1:{go_port}"

    cdp_port = get_free_port()
    chrome_dir = tempfile.mkdtemp(prefix="echotalk-261-cdp-")
    chrome_proc = None

    try:
        for _ in range(40):
            try:
                c, _ = await http_json(f"{app_url}/api/settings", timeout=2.0)
                if c == 200:
                    break
            except Exception:
                await asyncio.sleep(0.1)

        _, wrap = await http_json(f"{app_url}/api/settings")
        cfg = wrap["settings"]
        cfg["engine"] = "local"
        cfg["mode"] = "live"
        cfg["offlineStrict"] = True
        cfg["targetLang"] = "en"
        cfg["local"]["baseUrl"] = py_base
        cfg["local"]["whisperModel"] = "hybrid-phase26"
        c_save, _ = await http_json(f"{app_url}/api/settings", method="POST", body=cfg)
        assert c_save == 200

        chrome_proc = subprocess.Popen(
            [
                CHROME_BIN,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--disable-background-networking",
                "--autoplay-policy=no-user-gesture-required",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={chrome_dir}",
                app_url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        tab_ws = ""
        for _ in range(40):
            try:
                _, targets = await http_json(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0)
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        tab_ws = t["webSocketDebuggerUrl"]
                        break
                if tab_ws:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.15)
        assert tab_ws, "Chrome CDP target did not appear"

        async with websockets.connect(tab_ws, max_size=8_000_000) as ws:
            box = [0]
            await asyncio.sleep(0.7)

            await cdp_eval(ws, box, """
            (() => {
              window.__coachResponses = [];
              const origFetch = window.fetch.bind(window);
              window.fetch = async (...args) => {
                const res = await origFetch(...args);
                const u = typeof args[0] === 'string' ? args[0] : (args[0]?.url || '');
                if (u.includes('/api/coach/turn')) {
                  const clone = res.clone();
                  let data = null;
                  try { data = await clone.json(); } catch (_) {}
                  window.__coachResponses.push({ status: res.status, data });
                }
                return res;
              };
              const ptt = document.getElementById('chk-live-ptt');
              if (ptt) ptt.checked = true;
              window.EchoAudio.MicCapture.prototype.start = async function({ onPCM }) {
                this.sampleRate = 16000;
                this.active = true;
                window.__emitMockPCM = (amp) => {
                  const a = new Int16Array(1280);
                  for (let i = 0; i < a.length; i++) a[i] = Math.round(amp * Math.sin(i * 0.15));
                  onPCM(a, '', amp / 32768);
                };
                return true;
              };
              document.getElementById('btn-voice-main').click();
              return true;
            })()
            """)

            for _ in range(30):
                ready = await cdp_eval(ws, box, "typeof window.__emitMockPCM === 'function'")
                if ready:
                    break
                await asyncio.sleep(0.1)

            async def do_ptt_turn(expected_coach_count: int):
                await cdp_eval(ws, box, """
                (async () => {
                  document.dispatchEvent(new KeyboardEvent('keydown', { code: 'Space', key: ' ', bubbles: true }));
                  for (let i = 0; i < 10; i++) {
                    window.__emitMockPCM(9000);
                    await new Promise(r => setTimeout(r, 40));
                  }
                  document.dispatchEvent(new KeyboardEvent('keyup', { code: 'Space', key: ' ', bubbles: true }));
                  for (let i = 0; i < 4; i++) {
                    window.__emitMockPCM(0);
                    await new Promise(r => setTimeout(r, 40));
                  }
                  return true;
                })()
                """)
                deadline = time.time() + 6.0
                while time.time() < deadline:
                    cnt = await cdp_eval(ws, box, "window.__coachResponses.length")
                    if cnt >= expected_coach_count:
                        break
                    await asyncio.sleep(0.1)

            # 1. Single PTT turn
            await do_ptt_turn(1)
            c1 = await cdp_eval(ws, box, "window.__coachResponses[0]")
            r1_res = (c1.get("data") or {}).get("result") or {} if c1 else {}
            left_bubbles = await cdp_eval(ws, box, "Array.from(document.querySelectorAll('.msg-text, .bubble')).map(e => e.textContent)")
            check(
                "P0-2 Turn 1 executes ASR exactly once (/ws/live only)",
                len(asr_calls) == 1 and asr_calls[0]["entry"] == "/ws/live",
                f"asr_calls={asr_calls}",
            )
            check(
                "P0-2 Turn 1 still runs Praat acoustic analysis on Track B WAV",
                len(acoustic_calls) == 1 and bool((r1_res.get("acoustic") or {}).get("available")),
                f"acoustic_calls={len(acoustic_calls)}",
            )
            check(
                "P0-2 Turn 1 sidecar shares exact server ASR transcript",
                bool(c1 and c1["status"] == 200 and r1_res.get("verbatimTranscript") == "Turn one mixed 早起."),
                f"sidecar={r1_res.get('verbatimTranscript')}, left={left_bubbles}",
            )

            # 2. Rapid consecutive Turn 2 & Turn 3 -> zero cross-turn transcript mixup
            await do_ptt_turn(2)
            await do_ptt_turn(3)
            c2 = await cdp_eval(ws, box, "window.__coachResponses[1]")
            c3 = await cdp_eval(ws, box, "window.__coachResponses[2]")
            t2_txt = ((c2.get("data") or {}).get("result") or {}).get("verbatimTranscript") if c2 else None
            t3_txt = ((c3.get("data") or {}).get("result") or {}).get("verbatimTranscript") if c3 else None
            check(
                "P0-2 Three consecutive Live turns execute 3 ASR calls total (1/turn) with zero cross-turn mixup",
                len(asr_calls) == 3
                and t2_txt == "Turn two mixed 外卖."
                and t3_txt == "Turn three mixed 加班.",
                f"asr_count={len(asr_calls)}, t2={t2_txt}, t3={t3_txt}",
            )

            # 3. Sidecar failure does not kill Live spoken session
            coach_llm_ShouldFail[0] = True
            await do_ptt_turn(4)
            c4 = await cdp_eval(ws, box, "window.__coachResponses[3]")
            live_metrics_len = await cdp_eval(ws, box, "window.__echoLiveMetrics ? window.__echoLiveMetrics.length : 0")
            coach_llm_ShouldFail[0] = False
            check(
                "P0-2 Sidecar LLM failure leaves main Live spoken session intact",
                bool(c4 and c4["status"] >= 400 and live_metrics_len == 4 and len(asr_calls) == 4),
                f"sidecar_status={c4['status'] if c4 else None}, live_turns_completed={live_metrics_len}",
            )

            # 4. Non-live Turn & Shadowing requests without liveTurnId still run independent /asr
            wav_io = io.BytesIO()
            sf.write(wav_io, np.zeros(8000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
            b64_wav = base64.b64encode(wav_io.getvalue()).decode("ascii")
            c_turn, _ = await http_json(
                f"{app_url}/api/coach/turn",
                method="POST",
                body={
                    "audioBase64": b64_wav,
                    "audioMime": "audio/wav",
                    "targetLang": "en",
                },
            )
            c_sh, _ = await http_json(
                f"{app_url}/api/coach/shadow",
                method="POST",
                body={
                    "audioBase64": b64_wav,
                    "audioMime": "audio/wav",
                    "targetLang": "en",
                    "targetSentence": "Shadowing independent check.",
                },
            )
            check(
                "P0-2 Independent Turn & Shadowing modes still execute independent /asr verification",
                c_turn == 200 and c_sh == 200 and len(asr_calls) == 6 and asr_calls[-1]["entry"] == "/asr" and asr_calls[-2]["entry"] == "/asr",
                f"turn_status={c_turn}, shadow_status={c_sh}, total_asr={len(asr_calls)}",
            )

            # 5. PTT 2-frame (~160ms) release & re-press merges cleanly into 1 WS ASR call & 1 sidecar card (0 /asr POSTs)
            before_asr = len(asr_calls)
            before_coach = await cdp_eval(ws, box, "window.__coachResponses.length")
            await cdp_eval(ws, box, """
            (async () => {
              document.dispatchEvent(new KeyboardEvent('keydown', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 8; i++) { window.__emitMockPCM(9000); await new Promise(r => setTimeout(r, 40)); }
              document.dispatchEvent(new KeyboardEvent('keyup', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 2; i++) { window.__emitMockPCM(0); await new Promise(r => setTimeout(r, 40)); }
              document.dispatchEvent(new KeyboardEvent('keydown', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 8; i++) { window.__emitMockPCM(7000); await new Promise(r => setTimeout(r, 40)); }
              document.dispatchEvent(new KeyboardEvent('keyup', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 6; i++) { window.__emitMockPCM(0); await new Promise(r => setTimeout(r, 40)); }
              return true;
            })()
            """)
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if (await cdp_eval(ws, box, "window.__coachResponses.length")) >= before_coach + 1:
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.25)
            after_coach = await cdp_eval(ws, box, "window.__coachResponses.length")
            new_asr = asr_calls[before_asr:]
            check(
                "PTT 2-frame (160ms) release merges into 1 WS ASR call and 1 sidecar card (0 /asr POSTs)",
                len(new_asr) == 1 and new_asr[0]["entry"] == "/ws/live" and after_coach == before_coach + 1,
                f"new_asr={new_asr}, coach_delta={after_coach - before_coach}",
            )

            # 6. Hands-free 10-frame (~800ms) pause creates 2 distinct user bubbles and 2 WS ASR calls
            before_asr = len(asr_calls)
            await cdp_eval(ws, box, "document.getElementById('chk-live-ptt').checked = false; true")
            await cdp_eval(ws, box, """
            (async () => {
              for (let i = 0; i < 8; i++) { window.__emitMockPCM(9000); await new Promise(r => setTimeout(r, 40)); }
              for (let i = 0; i < 10; i++) { window.__emitMockPCM(0); await new Promise(r => setTimeout(r, 40)); }
              for (let i = 0; i < 8; i++) { window.__emitMockPCM(7000); await new Promise(r => setTimeout(r, 40)); }
              for (let i = 0; i < 12; i++) { window.__emitMockPCM(0); await new Promise(r => setTimeout(r, 40)); }
              return true;
            })()
            """)
            await asyncio.sleep(0.5)
            user_bubbles = await cdp_eval(ws, box, "Array.from(document.querySelectorAll('.msg.user .bubble')).map(e => e.textContent)")
            hf_asr = asr_calls[before_asr:]
            await cdp_eval(ws, box, "document.getElementById('chk-live-ptt').checked = true; true")
            check(
                "Hands-free 10-frame pause preserves both user bubbles with 0 extra /asr calls",
                len(hf_asr) == 2
                and all(x["entry"] == "/ws/live" for x in hf_asr)
                and any("Handsfree bubble 1." in b for b in user_bubbles)
                and any("Handsfree bubble 2." in b for b in user_bubbles),
                f"hf_asr_entries={[x['entry'] for x in hf_asr]}, tail_bubbles={user_bubbles[-3:]}",
            )

            # 7. Delayed earlier sidecar response (2.2s) MUST NOT overwrite newer turn's active coaching card
            before_coach = await cdp_eval(ws, box, "window.__coachResponses.length")
            # Turn A (slow sidecar 2.2s)
            await cdp_eval(ws, box, """
            (async () => {
              document.dispatchEvent(new KeyboardEvent('keydown', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 8; i++) { window.__emitMockPCM(9000); await new Promise(r => setTimeout(r, 35)); }
              document.dispatchEvent(new KeyboardEvent('keyup', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 4; i++) { window.__emitMockPCM(0); await new Promise(r => setTimeout(r, 35)); }
              return true;
            })()
            """)
            await asyncio.sleep(0.25)
            # Turn B (fast sidecar) right away while Turn A sidecar is still sleeping!
            await cdp_eval(ws, box, """
            (async () => {
              document.dispatchEvent(new KeyboardEvent('keydown', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 8; i++) { window.__emitMockPCM(8000); await new Promise(r => setTimeout(r, 35)); }
              document.dispatchEvent(new KeyboardEvent('keyup', { code: 'Space', key: ' ', bubbles: true }));
              for (let i = 0; i < 4; i++) { window.__emitMockPCM(0); await new Promise(r => setTimeout(r, 35)); }
              return true;
            })()
            """)
            deadline = time.time() + 6.0
            while time.time() < deadline:
                if (await cdp_eval(ws, box, "window.__coachResponses.length")) >= before_coach + 2:
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.2)
            active_panel_text = await cdp_eval(ws, box, "document.getElementById('coach-panel')?.textContent || ''")
            check(
                "Delayed Turn A sidecar response does NOT overwrite newer Turn B active coaching card",
                "Fast Turn B." in active_panel_text and "Slow Turn A." not in active_panel_text,
                f"coach_panel_has_B={'Fast Turn B.' in active_panel_text}, has_A={'Slow Turn A.' in active_panel_text}",
            )

    finally:
        if chrome_proc is not None:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except Exception:
                chrome_proc.kill()
        go_proc.terminate()
        try:
            go_proc.wait(timeout=5)
        except Exception:
            go_proc.kill()
        uv.should_exit = True

    print(f"\nSummary: {len(passed)} passed, {len(failed)} failed")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
