#!/usr/bin/env python3
"""
EchoTalk Phase 2.5 Continuous Offline Soak Test (Default: 30 Minutes)
Runs continuous offline voice turns + periodic barge-in interrupts over local Go -> MLX pipeline,
recording P50/P95 T0->T6 latency, Python RSS, MLX Metal Active/Peak, sysctl vm.swapusage delta,
and macOS memory_pressure.

Usage:
  local-engine/.venv/bin/python scripts/soak_test.py --minutes 30
  local-engine/.venv/bin/python scripts/soak_test.py --turns 10 --report /tmp/soak.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import soundfile as sf
import websockets

from verify_phase25 import get_memory_pressure, get_swap_mb, synth_mixed_wav


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(len(s) - 1, f + 1)
    if f == c:
        return round(s[f], 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


def fetch_health(local_url: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{local_url}/health", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


async def run_soak(go_url: str, local_url: str, minutes: float, max_turns: int, pause_sec: float) -> dict[str, Any]:
    clips = [
        ("en", synth_mixed_wav([("en", "I forgot to bring my"), ("zh", "充电宝")])),
        ("en", synth_mixed_wav([("en", "Could you help me"), ("zh", "办一下退税")])),
        ("ja", synth_mixed_wav([("ja", "駅まで"), ("zh", "怎么走"), ("ja", "ですか")])),
        ("en", synth_mixed_wav([("en", "My flight was delayed because of"), ("zh", "那个暴雨")])),
    ]
    pcm_clips = []
    for lang, wav in clips:
        pcm, _ = sf.read(__import__("io").BytesIO(wav), dtype="int16", always_2d=False)
        pcm_clips.append((lang, pcm.tobytes()))

    swap_start = get_swap_mb()
    health_start = fetch_health(local_url)
    pressure_start = get_memory_pressure()
    t_start = time.time()
    deadline = t_start + minutes * 60.0 if minutes > 0 else float("inf")

    t6_t1_list: list[float] = []
    t6_t0_ptt_list: list[float] = []
    barge_in_list: list[float] = []
    samples: list[dict[str, Any]] = []
    turn_idx = 0

    ws_url = go_url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/") + "/ws/live?provider=local&lang=en&level=intermediate&feedbackStyle=sage"
    async with websockets.connect(ws_url, max_size=16_000_000) as ws:
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
        assert ready.get("type") == "ready", f"Expected ready, got {ready}"

        while time.time() < deadline and (max_turns <= 0 or turn_idx < max_turns):
            lang, pcm_bytes = pcm_clips[turn_idx % len(pcm_clips)]
            for off in range(0, len(pcm_bytes), 2560):
                b64 = base64.b64encode(pcm_bytes[off: off + 2560]).decode("ascii")
                await ws.send(json.dumps({"type": "audio", "data": b64}))
            t0 = time.perf_counter() * 1000.0
            await asyncio.sleep(0.16)  # realistic PTT tail
            t1 = time.perf_counter() * 1000.0
            await ws.send(json.dumps({"type": "end_turn", "t0Ms": round(t0, 1), "t1Ms": round(t1, 1), "mode": "ptt"}))

            t6 = None
            metrics: dict[str, Any] = {}
            do_barge = (turn_idx % 4 == 3)
            barge_sent = 0.0

            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
                mt = msg.get("type")
                if mt == "audio_delta":
                    if t6 is None:
                        t6 = time.perf_counter() * 1000.0
                        if do_barge:
                            barge_sent = time.perf_counter() * 1000.0
                            await ws.send(json.dumps({"type": "interrupt"}))
                elif mt == "interrupted" and do_barge and barge_sent > 0:
                    barge_in_list.append(round(time.perf_counter() * 1000.0 - barge_sent, 1))
                    break
                elif mt == "metrics":
                    metrics = msg
                elif mt == "turn_complete":
                    break
                elif mt == "error":
                    raise RuntimeError(f"Soak error at turn {turn_idx}: {msg}")

            if t6 is not None:
                t6_t1_list.append(round(t6 - t1, 1))
                t6_t0_ptt_list.append(round(t6 - t0, 1))

            h = fetch_health(local_url)
            sw = get_swap_mb()
            row = {
                "turn": turn_idx + 1,
                "elapsedSec": round(time.time() - t_start, 1),
                "t6MinusT1Ms": round(t6 - t1, 1) if t6 else -1,
                "t6MinusT0PttMs": round(t6 - t0, 1) if t6 else -1,
                "promptTokens": metrics.get("promptTokens", 0),
                "rssMb": h["memoryMb"]["rssMb"],
                "metalActiveMb": h["memoryMb"]["metalActiveMb"],
                "metalPeakMb": h["memoryMb"]["metalPeakMb"],
                "swapUsedMb": sw["usedMb"],
            }
            samples.append(row)
            print(f"[soak turn {row['turn']}] elapsed={row['elapsedSec']}s T6-T0={row['t6MinusT0PttMs']}ms T6-T1={row['t6MinusT1Ms']}ms promptTok={row['promptTokens']} RSS={row['rssMb']}MB Metal={row['metalActiveMb']}/{row['metalPeakMb']}MB Swap={row['swapUsedMb']}MB", flush=True)
            turn_idx += 1
            if pause_sec > 0 and time.time() < deadline and (max_turns <= 0 or turn_idx < max_turns):
                await asyncio.sleep(pause_sec)

    swap_end = get_swap_mb()
    health_end = fetch_health(local_url)
    pressure_end = get_memory_pressure()

    return {
        "durationSec": round(time.time() - t_start, 1),
        "completedTurns": turn_idx,
        "t6MinusT1P50Ms": percentile(t6_t1_list, 50),
        "t6MinusT1P95Ms": percentile(t6_t1_list, 95),
        "t6MinusT0PttP50Ms": percentile(t6_t0_ptt_list, 50),
        "t6MinusT0PttP95Ms": percentile(t6_t0_ptt_list, 95),
        "bargeInP50Ms": percentile(barge_in_list, 50),
        "bargeInMaxMs": max(barge_in_list) if barge_in_list else 0.0,
        "rssStartMb": health_start["memoryMb"]["rssMb"],
        "rssEndMb": health_end["memoryMb"]["rssMb"],
        "metalPeakMb": health_end["memoryMb"]["metalPeakMb"],
        "swapStartMb": swap_start["usedMb"],
        "swapEndMb": swap_end["usedMb"],
        "swapDeltaMb": round(swap_end["usedMb"] - swap_start["usedMb"], 2),
        "memoryPressureStart": pressure_start,
        "memoryPressureEnd": pressure_end,
        "samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="EchoTalk continuous offline soak test")
    ap.add_argument("--go-url", default="http://127.0.0.1:3890")
    ap.add_argument("--local-url", default="http://127.0.0.1:3891")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--turns", type=int, default=0, help="If >0, stop after N turns")
    ap.add_argument("--pause", type=float, default=2.0, help="Pause seconds between turns")
    ap.add_argument("--report", default="", help="Optional JSON output path")
    args = ap.parse_args()

    res = asyncio.run(run_soak(args.go_url, args.local_url, args.minutes, args.turns, args.pause))
    print("\n=== SOAK TEST SUMMARY ===")
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, ensure_ascii=False, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
