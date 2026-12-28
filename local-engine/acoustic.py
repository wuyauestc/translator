"""
EchoTalk Phase 2 Acoustic Engine (100% Local & Offline)
Uses Praat (parselmouth) to extract speaker-normalized relative semitone F0 contours,
honest unvoiced gaps (never falsely interpolating across Japanese vowel devoicing),
recording quality (SNR / clipping), and original duration ratios.
"""

from __future__ import annotations

import base64
import io
import math
from typing import Any

import numpy as np
import parselmouth
import soundfile as sf


def decode_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def trim_leading_trailing_silence(samples: np.ndarray, sr: int, pad_ms: int = 60) -> tuple[np.ndarray, int]:
    if len(samples) == 0:
        return samples, 0
    frame = max(1, int(sr * 0.02))
    n_frames = len(samples) // frame
    if n_frames <= 2:
        return samples, 0
    rms = np.array([
        float(np.sqrt(np.mean(samples[i * frame:(i + 1) * frame] ** 2)))
        for i in range(n_frames)
    ])
    peak_rms = float(np.max(rms)) if len(rms) else 0.0
    if peak_rms < 1e-4:
        return samples, 0
    thresh = max(0.008, peak_rms * 0.08)
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return samples, 0
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(active[0]) * frame - pad)
    end = min(len(samples), (int(active[-1]) + 1) * frame + pad)
    return samples[start:end], start


def measure_quality(samples: np.ndarray, sr: int) -> dict[str, Any]:
    n = len(samples)
    dur_ms = int(round(n / max(1, sr) * 1000))
    if n < sr * 0.15:
        return {
            "ok": False,
            "snrDb": 0.0,
            "clipped": False,
            "durationMs": dur_ms,
            "voicedRatio": 0.0,
            "warning": "录音过短（不足 0.15 秒），声学证据不足。",
        }

    abs_s = np.abs(samples)
    clipped_ratio = float(np.mean(abs_s >= 0.985))
    clipped = clipped_ratio > 0.004

    frame = max(1, int(sr * 0.02))
    rms = np.array([
        float(np.sqrt(np.mean(samples[i * frame:(i + 1) * frame] ** 2)))
        for i in range(max(1, n // frame))
    ])
    noise_floor = float(np.percentile(rms, 15)) + 1e-6
    speech_lvl = float(np.percentile(rms, 90)) + 1e-6
    snr_db = float(20.0 * math.log10(speech_lvl / noise_floor))

    ok = True
    warnings = []
    if speech_lvl < 0.008:
        ok = False
        warnings.append("麦克风音量过低，声学证据不足，请靠近麦克风重试")
    if clipped:
        warnings.append("录音存在轻微爆音限幅，建议稍离麦克风 5–10cm")
    if snr_db < 7.0 and speech_lvl >= 0.008:
        warnings.append("环境底噪偏高，F0 音高曲线置信度可能下降")

    return {
        "ok": ok,
        "snrDb": round(snr_db, 1),
        "clipped": clipped,
        "durationMs": dur_ms,
        "voicedRatio": 0.0,
        "warning": "；".join(warnings),
    }


def extract_f0_semitone_curve(samples: np.ndarray, sr: int, max_points: int = 80) -> dict[str, Any]:
    """
    Extract speaker-normalized relative semitone F0 contour using Praat:
        F_rel = 12 * log2(F0 / F_median)
    Unvoiced frames are explicitly encoded as None (null in JSON) — NEVER falsely interpolated!
    """
    trimmed, _ = trim_leading_trailing_silence(samples, sr)
    dur_ms = int(round(len(trimmed) / max(1, sr) * 1000))
    if len(trimmed) < int(sr * 0.12):
        return {
            "durationMs": dur_ms,
            "medianF0Hz": 0.0,
            "pitchRangeSt": 0.0,
            "voicedRatio": 0.0,
            "curve": [],
        }

    snd = parselmouth.Sound(trimmed.astype(np.float64), sampling_frequency=float(sr))
    # Wide human speech pitch range (65Hz bass male .. 520Hz high female)
    pitch = snd.to_pitch(time_step=0.015, pitch_floor=65.0, pitch_ceiling=520.0)
    freqs = pitch.selected_array["frequency"]
    times = pitch.xs()

    # Reliable voiced frames only
    voiced = freqs[(freqs > 65.0) & (freqs < 520.0)]
    voiced_ratio = float(len(voiced) / max(1, len(freqs)))
    if len(voiced) < 4:
        return {
            "durationMs": dur_ms,
            "medianF0Hz": 0.0,
            "pitchRangeSt": 0.0,
            "voicedRatio": round(voiced_ratio, 2),
            "curve": [],
        }

    # Octave-error guard: filter extreme outliers beyond +/- 14 semitones from median
    median_f0 = float(np.median(voiced))
    rel_all = []
    for f in voiced:
        st = 12.0 * math.log2(float(f) / median_f0)
        if -14.0 <= st <= 14.0:
            rel_all.append(st)
    if len(rel_all) >= 4:
        p10, p90 = float(np.percentile(rel_all, 10)), float(np.percentile(rel_all, 90))
        pitch_range_st = round(max(0.0, p90 - p10), 1)
    else:
        pitch_range_st = 0.0

    # Compute local RMS energy aligned with pitch frames
    n_samples = len(trimmed)
    half_win = max(1, int(sr * 0.015))
    raw_rms = []
    for t in times:
        c = int(round(float(t) * sr))
        lo, hi = max(0, c - half_win), min(n_samples, c + half_win)
        seg = trimmed[lo:hi]
        raw_rms.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    max_rms = max(raw_rms) if raw_rms else 1.0
    if max_rms < 1e-6:
        max_rms = 1.0

    # Downsample gracefully to <= max_points while preserving unvoiced None gaps
    step = max(1, int(math.ceil(len(times) / max_points)))
    curve = []
    t0 = float(times[0]) if len(times) else 0.0
    for i in range(0, len(times), step):
        f = float(freqs[i])
        st_val = None
        if 65.0 < f < 520.0:
            st = 12.0 * math.log2(f / median_f0)
            if -14.0 <= st <= 14.0:
                st_val = round(st, 2)
        curve.append({
            "t": round(float(times[i]) - t0, 3),
            "st": st_val,
            "rms": round(raw_rms[i] / max_rms, 3),
        })

    return {
        "durationMs": dur_ms,
        "medianF0Hz": round(median_f0, 1),
        "pitchRangeSt": pitch_range_st,
        "voicedRatio": round(voiced_ratio, 2),
        "curve": curve,
    }


def analyze_acoustic_pair(
    user_wav_bytes: bytes,
    ref_wav_bytes: bytes | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    user_samples, user_sr = decode_wav_bytes(user_wav_bytes)
    quality = measure_quality(user_samples, user_sr)
    user_feat = extract_f0_semitone_curve(user_samples, user_sr)
    quality["voicedRatio"] = user_feat["voicedRatio"]

    ref_feat = None
    if ref_wav_bytes:
        try:
            ref_samples, ref_sr = decode_wav_bytes(ref_wav_bytes)
            ref_feat = extract_f0_semitone_curve(ref_samples, ref_sr)
        except Exception:
            ref_feat = None

    observations: list[str] = []
    verdict = "clear"

    if not quality["ok"] or len(user_feat["curve"]) < 4:
        verdict = "insufficient_evidence"
        observations.append(quality.get("warning") or "有效浊音帧不足，本次不做声学判定，请靠近麦克风清晰再录一次。")
    else:
        if quality.get("warning"):
            observations.append(quality["warning"])

        pr = user_feat["pitchRangeSt"]
        if pr < 2.2:
            verdict = "review_suggested"
            if lang == "ja":
                observations.append(f"语调起伏偏平（有效音域 {pr} 半音），日语高低音调落差不够明显，建议对照示范曲线把降调核落下去。")
            else:
                observations.append(f"语调起伏偏平（有效音域 {pr} 半音），英语重音峰与弱读对比偏弱，可适当拉大重读词的高低与音量落差。")
        else:
            observations.append(f"声音有效音域 {pr} 半音，基频起伏自然清晰。")

        if ref_feat and ref_feat["durationMs"] > 150:
            dur_ratio = round(user_feat["durationMs"] / max(1, ref_feat["durationMs"]), 2)
            if dur_ratio < 0.72:
                verdict = "review_suggested"
                if lang == "ja":
                    observations.append(f"总时长偏短（约为母语示范的 {dur_ratio:.2f}x），可能存在长音（ー）或促音（っ）拍长不足。")
                else:
                    observations.append(f"语速偏快（约为示范时长的 {dur_ratio:.2f}x），重读元音可能被压缩，建议放慢让重音音节更饱满。")
            elif dur_ratio > 1.48:
                verdict = "review_suggested"
                observations.append(f"总时长偏长（约为示范的 {dur_ratio:.2f}x），词间停顿或拖音偏多，可尝试把短语连成一口气。")
            else:
                observations.append(f"整体语速与节拍比例稳健（示范比 {dur_ratio:.2f}x）。")

            if ref_feat["pitchRangeSt"] > 3.5 and pr < ref_feat["pitchRangeSt"] * 0.55:
                verdict = "review_suggested"
                observations.append(f"音高动态约为母语示范（{ref_feat['pitchRangeSt']} 半音）的一半，可点「原声 vs 示范连播」对照起伏。")
        else:
            dur_ratio = 0.0

    report: dict[str, Any] = {
        "available": True,
        "evidenceLevel": "L3",
        "verdict": verdict,
        "durationMs": user_feat["durationMs"],
        "medianF0Hz": user_feat["medianF0Hz"],
        "pitchRangeSt": user_feat["pitchRangeSt"],
        "quality": quality,
        "userCurve": user_feat["curve"],
        "observations": observations,
    }
    if ref_feat and len(ref_feat["curve"]) >= 4:
        report["refDurationMs"] = ref_feat["durationMs"]
        report["durationRatio"] = round(user_feat["durationMs"] / max(1, ref_feat["durationMs"]), 2)
        report["refPitchRangeSt"] = ref_feat["pitchRangeSt"]
        report["refCurve"] = ref_feat["curve"]
    return report


def decode_base64_audio(b64: str) -> bytes:
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64.strip())
