"""
EchoTalk Phase 2.5 Acoustic Engine (100% Local & Offline)
Uses Praat (parselmouth) to extract speaker-normalized relative semitone F0 contours,
honest unvoiced gaps, separate Pitch Contour vs Duration/Rhythm analyses,
and directional contour matching (Pearson r + slope agreement + peak-valley alignment).

HONESTY CONTRACT:
- Measures F0 trajectory, energy, duration, SNR, and clipping ONLY.
- NEVER claims to certify English spectral/formant phonemes (/θ/ vs /s/, /r/ vs /l/, /ɪ/ vs /iː/, /æ/ vs /ɛ/).
- NEVER returns "clear" when reference audio is absent, recording quality fails, or F0 direction contradicts reference!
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
            "severeClipping": False,
            "durationMs": dur_ms,
            "voicedRatio": 0.0,
            "warning": "录音过短（不足 0.15 秒），声学证据不足。",
        }

    abs_s = np.abs(samples)
    clipped_ratio = float(np.mean(abs_s >= 0.985))
    clipped = clipped_ratio > 0.004
    severe_clipping = clipped_ratio > 0.03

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
    if severe_clipping:
        ok = False
        warnings.append("录音存在严重削峰爆音，声学测量不可靠，请离麦克风稍远重试")
    elif clipped:
        warnings.append("录音存在轻微爆音限幅，建议稍离麦克风 5–10cm")
    if snr_db < 6.0 and speech_lvl >= 0.008:
        warnings.append("环境底噪偏高，F0 音高曲线置信度可能下降")

    return {
        "ok": ok,
        "snrDb": round(snr_db, 1),
        "clipped": clipped,
        "severeClipping": severe_clipping,
        "durationMs": dur_ms,
        "voicedRatio": 0.0,
        "warning": "；".join(warnings),
    }


def extract_f0_semitone_curve(samples: np.ndarray, sr: int, max_points: int = 80) -> dict[str, Any]:
    """
    Extract speaker-normalized relative semitone F0 contour using Praat:
        F_rel = 12 * log2(F0 / F_median)
    Preserves honest unvoiced gaps (None) and continuous timeline t (seconds).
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
    pitch = snd.to_pitch(time_step=0.015, pitch_floor=65.0, pitch_ceiling=520.0)
    freqs = pitch.selected_array["frequency"]
    times = pitch.xs()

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


def measure_max_internal_pause_ms(curve: list[dict[str, Any]]) -> int:
    """
    Measure the longest internal low-energy closure / silence gap (ms) strictly INSIDE
    active speech (between the first and last voiced/active frames).
    Detects missing stop-closure geminates (促音 っ) or mid-utterance hesitation pauses.
    """
    if len(curve) < 4:
        return 0
    active_idx = [i for i, p in enumerate(curve) if (p.get("st") is not None) or float(p.get("rms") or 0.0) >= 0.08]
    if len(active_idx) < 2:
        return 0
    first_i, last_i = active_idx[0], active_idx[-1]
    if last_i - first_i < 2:
        return 0

    max_gap_sec = 0.0
    gap_start: float | None = None
    for i in range(first_i, last_i + 1):
        p = curve[i]
        is_silent = float(p.get("rms") or 0.0) < 0.06 and (p.get("st") is None)
        t_cur = float(p.get("t") or 0.0)
        if is_silent:
            if gap_start is None:
                prev_t = float(curve[max(first_i, i - 1)].get("t") or t_cur)
                gap_start = 0.5 * (prev_t + t_cur)
        else:
            if gap_start is not None:
                prev_t = float(curve[i - 1].get("t") or t_cur)
                gap_end = 0.5 * (prev_t + t_cur)
                max_gap_sec = max(max_gap_sec, gap_end - gap_start)
                gap_start = None
    return int(round(max_gap_sec * 1000))


def _resample_voiced_contour(curve: list[dict[str, Any]], bins: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """
    Resample a curve onto normalized [0..1] relative timeline bins ONLY where voiced frames exist.
    Returns (values[bins], valid_mask[bins]). Unvoiced bins stay False (never falsely interpolated across gaps!).
    """
    vals = np.zeros(bins, dtype=np.float64)
    counts = np.zeros(bins, dtype=np.int32)
    if not curve:
        return vals, counts > 0
    t_max = max(0.05, float(curve[-1]["t"]))
    for p in curve:
        if p["st"] is None:
            continue
        idx = min(bins - 1, max(0, int((float(p["t"]) / t_max) * bins)))
        vals[idx] += float(p["st"])
        counts[idx] += 1
    mask = counts > 0
    vals[mask] = vals[mask] / counts[mask]
    return vals, mask


def compare_pitch_contours(
    user_curve: list[dict[str, Any]],
    ref_curve: list[dict[str, Any]],
    user_range: float,
    ref_range: float,
    lang: str,
) -> dict[str, Any]:
    """
    Compare directional pitch shape (Pearson r, global slope sign, peak/valley position, MAE)
    on overlapping voiced timeline bins without hallucinating over unvoiced gaps.
    """
    u_vals, u_mask = _resample_voiced_contour(user_curve, 24)
    r_vals, r_mask = _resample_voiced_contour(ref_curve, 24)
    both = u_mask & r_mask
    overlap = int(np.sum(both))

    if overlap < 5:
        return {
            "verdict": "insufficient_evidence",
            "overlapBins": overlap,
            "correlation": None,
            "maeSt": None,
            "directionMatch": None,
            "peakOffset": None,
            "summary": "有效浊音重叠帧不足（可能停顿过多或清化区间占比高），暂不做音高走向判定。",
        }

    u = u_vals[both]
    r = r_vals[both]
    x = np.arange(overlap, dtype=np.float64)

    # Global linear trend slope (rising vs falling!)
    u_slope = float(np.polyfit(x, u, 1)[0])
    r_slope = float(np.polyfit(x, r, 1)[0])
    # Meaningful trend threshold: >= 0.08 semitone per bin (~1.9 st across utterance)
    u_dir = "rising" if u_slope > 0.08 else ("falling" if u_slope < -0.08 else "level")
    r_dir = "rising" if r_slope > 0.08 else ("falling" if r_slope < -0.08 else "level")
    opposite_trend = (u_dir == "rising" and r_dir == "falling") or (u_dir == "falling" and r_dir == "rising")
    direction_match = not opposite_trend

    # Pearson correlation of relative semitone trajectories
    u_std = float(np.std(u))
    r_std = float(np.std(r))
    if u_std > 0.25 and r_std > 0.25:
        corr = float(np.corrcoef(u, r)[0, 1])
    else:
        corr = 0.0

    # Peak & valley relative position comparison (0..1)
    u_peak_pos = float(np.argmax(u)) / max(1, overlap - 1)
    r_peak_pos = float(np.argmax(r)) / max(1, overlap - 1)
    u_valley_pos = float(np.argmin(u)) / max(1, overlap - 1)
    r_valley_pos = float(np.argmin(r)) / max(1, overlap - 1)
    peak_offset = round(abs(u_peak_pos - r_peak_pos), 2)
    valley_offset = round(abs(u_valley_pos - r_valley_pos), 2)
    mae_st = round(float(np.mean(np.abs(u - r))), 2)

    # Strict verdict rules: opposite contour direction or negative/low correlation MUST trigger review_suggested!
    verdict = "clear"
    notes: list[str] = []
    if opposite_trend:
        verdict = "review_suggested"
        dir_zh = {"rising": "上升", "falling": "下降", "level": "平稳"}
        notes.append(f"音高整体走向与示范相反（你的曲线呈{dir_zh[u_dir]}，母语示范呈{dir_zh[r_dir]}，相关性 r={corr:.2f}），建议重点对照蓝色与金色曲线调整升降方向。")
    elif u_std > 0.35 and r_std > 0.35 and corr < 0.25:
        verdict = "review_suggested"
        notes.append(f"音高曲线走向与示范差异较大（相关性 r={corr:.2f}，峰位偏差 {int(peak_offset * 100)}%），建议结合下方曲线复听高低转折点。")
    elif peak_offset > 0.40 and ref_range >= 3.0:
        verdict = "review_suggested"
        if lang == "ja":
            notes.append(f"最高音峰位置相对示范偏移约 {int(peak_offset * 100)}%，请对照确认日语高低降调核是否落在了正确拍位。")
        else:
            notes.append(f"重音音高峰位相对示范偏移约 {int(peak_offset * 100)}%，可对照示范把核心重音峰对齐。")
    elif ref_range >= 3.5 and user_range < max(2.0, ref_range * 0.5):
        verdict = "review_suggested"
        notes.append(f"你的音高起伏偏平（{user_range} 半音 vs 示范 {ref_range} 半音），建议适当拉开高低落差。")
    else:
        notes.append(f"相对音高走向与示范趋势基本一致（相关性 r={corr:.2f}，平均差 {mae_st} 半音）。")

    return {
        "verdict": verdict,
        "overlapBins": overlap,
        "correlation": round(corr, 3),
        "maeSt": mae_st,
        "userTrend": u_dir,
        "refTrend": r_dir,
        "directionMatch": direction_match,
        "peakOffset": peak_offset,
        "valleyOffset": valley_offset,
        "summary": " ".join(notes),
    }


def analyze_acoustic_pair(
    user_wav_bytes: bytes,
    ref_wav_bytes: bytes | None = None,
    lang: str = "en",
    drill_category: str = "",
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
    has_valid_ref = ref_feat is not None and len(ref_feat["curve"]) >= 4 and ref_feat["durationMs"] > 120

    # Separate Pitch Analysis & Duration Analysis explicitly!
    pitch_analysis: dict[str, Any] = {
        "verdict": "insufficient_evidence",
        "summary": "暂无示范对照，仅展示你的 F0 音高曲线。",
    }
    duration_analysis: dict[str, Any] = {
        "verdict": "insufficient_evidence",
        "durationMs": user_feat["durationMs"],
        "summary": "暂无示范时长对照。",
    }

    # Explicit honest scope note for spectral/formant phoneme & mora-aligned geminate drills
    phoneme_notice = ""
    if drill_category == "minimal_pair":
        phoneme_notice = "说明：当前 L3 声学引擎测量的是 F0 音高走向与时长节拍；/θ/-/s/、/r/-/l/、/ɪ/-/iː/、/æ/-/ɛ/ 等音素音色差异尚未自动判定，请配合盲听与「原声 vs 示范连播」人工复听。"
    elif drill_category == "geminate" or (lang == "ja" and drill_category == "prosody"):
        phoneme_notice = "说明：当前 L3 声学引擎测量总时长比例与句内闭塞/停顿是否存在；尚未做拍（Mora）级强制对齐，暂不自动判定促音或长音具体落在哪一拍。"

    if not quality["ok"] or len(user_feat["curve"]) < 4:
        verdict = "insufficient_evidence"
        msg = quality.get("warning") or "有效浊音帧不足，声学证据不足，暂不做判定。"
        observations.append(msg)
        pitch_analysis["summary"] = msg
        duration_analysis["summary"] = msg
    elif not has_valid_ref:
        # Honest rule: WITHOUT a reference recording, NEVER declare "clear" match!
        verdict = "insufficient_evidence"
        if quality.get("warning"):
            observations.append(quality["warning"])
        observations.append(f"已提取你的相对半音 F0 曲线（中位 {user_feat['medianF0Hz']}Hz，音域 {user_feat['pitchRangeSt']} 半音，时长 {user_feat['durationMs']}ms）；因缺少同句示范对照，仅作可视化观察，不做通过判定。")
        pitch_analysis = {
            "verdict": "insufficient_evidence",
            "summary": f"已测得有效音域 {user_feat['pitchRangeSt']} 半音（无示范参考，暂不判定音调匹配）。",
        }
        duration_analysis = {
            "verdict": "insufficient_evidence",
            "durationMs": user_feat["durationMs"],
            "summary": f"录音有效时长 {user_feat['durationMs']}ms（无示范参考，暂不判定拍长）。",
        }
    else:
        if quality.get("warning"):
            observations.append(quality["warning"])

        # 1. Directional Pitch Contour Analysis
        pitch_analysis = compare_pitch_contours(
            user_feat["curve"],
            ref_feat["curve"],
            user_feat["pitchRangeSt"],
            ref_feat["pitchRangeSt"],
            lang,
        )
        observations.append("【音高走势】" + pitch_analysis["summary"])

        # 2. Independent Duration / Rhythm & Internal Pause/Closure Analysis (preserving original unwarped duration!)
        dur_ratio = round(user_feat["durationMs"] / max(1, ref_feat["durationMs"]), 2)
        user_pause_ms = measure_max_internal_pause_ms(user_feat["curve"])
        ref_pause_ms = measure_max_internal_pause_ms(ref_feat["curve"])
        pause_mismatch = False
        dur_verdict = "clear"
        if dur_ratio < 0.72:
            dur_verdict = "review_suggested"
            if lang == "ja":
                dur_msg = f"总时长偏短（示范比 {dur_ratio:.2f}x），可能存在长音（ー）或促音（っ）拍长不足。"
            else:
                dur_msg = f"语速偏快（示范比 {dur_ratio:.2f}x），重读元音可能被压缩。"
        elif dur_ratio > 1.48:
            dur_verdict = "review_suggested"
            dur_msg = f"总时长偏长（示范比 {dur_ratio:.2f}x），词间停顿或拖拍偏多。"
        else:
            dur_msg = f"总时长比例稳健（你的 {user_feat['durationMs']}ms vs 示范 {ref_feat['durationMs']}ms，比例 {dur_ratio:.2f}x；注：当前仅核验总时长与闭塞存在性，未定位具体拍位）。"

        # Check internal silence / geminate stop-closure mismatch even when overall duration matches!
        if ref_pause_ms >= 140 and user_pause_ms < ref_pause_ms * 0.45 and (ref_pause_ms - user_pause_ms) >= 100:
            dur_verdict = "review_suggested"
            pause_mismatch = True
            dur_msg += f" 示范句中存在约 {ref_pause_ms}ms 的内部闭塞/停顿区间（如促音っ或分句停顿），而你的录音连续无停顿（{user_pause_ms}ms），建议复听拍长结构。"
        elif user_pause_ms >= 220 and ref_pause_ms < 80 and (user_pause_ms - ref_pause_ms) >= 150:
            dur_verdict = "review_suggested"
            pause_mismatch = True
            dur_msg += f" 句中出现约 {user_pause_ms}ms 的额外停顿（示范仅 {ref_pause_ms}ms），建议复听连贯度。"

        duration_analysis = {
            "verdict": dur_verdict,
            "durationMs": user_feat["durationMs"],
            "refDurationMs": ref_feat["durationMs"],
            "durationRatio": dur_ratio,
            "internalPauseMs": user_pause_ms,
            "refInternalPauseMs": ref_pause_ms,
            "pauseMismatch": pause_mismatch,
            "summary": dur_msg,
        }
        observations.append("【时长节拍】" + dur_msg)

        # Combine conservatively: BOTH pitch and duration must be clear; spectral phoneme drills NEVER auto-certify phoneme correctness!
        if pitch_analysis["verdict"] == "insufficient_evidence":
            verdict = "insufficient_evidence"
        elif pitch_analysis["verdict"] == "review_suggested" or dur_verdict == "review_suggested":
            verdict = "review_suggested"
        else:
            verdict = "clear"

    if phoneme_notice:
        observations.append(phoneme_notice)

    report: dict[str, Any] = {
        "available": True,
        "evidenceLevel": "L3",
        "verdict": verdict,
        "durationMs": user_feat["durationMs"],
        "medianF0Hz": user_feat["medianF0Hz"],
        "pitchRangeSt": user_feat["pitchRangeSt"],
        "quality": quality,
        "pitchAnalysis": pitch_analysis,
        "durationAnalysis": duration_analysis,
        "phonemeStatus": "not_evaluated" if drill_category == "minimal_pair" else "prosody_only",
        "phonemeNotice": phoneme_notice,
        "userCurve": user_feat["curve"],
        "observations": observations,
    }
    if has_valid_ref:
        report["refDurationMs"] = ref_feat["durationMs"]
        report["durationRatio"] = round(user_feat["durationMs"] / max(1, ref_feat["durationMs"]), 2)
        report["refPitchRangeSt"] = ref_feat["pitchRangeSt"]
        report["refCurve"] = ref_feat["curve"]
    return report


def decode_base64_audio(b64: str) -> bytes:
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64.strip())
