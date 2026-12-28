"""
Automated Phase 2.5 unit tests for local-engine/acoustic.py & language/context utilities.
Includes the mandatory adversarial test:
  User F0 rising 150Hz -> 280Hz vs Reference F0 falling 280Hz -> 150Hz
  (identical pitch range and identical duration MUST NOT be judged 'clear'!)
"""

from __future__ import annotations

import io
import math
import unittest

import numpy as np
import soundfile as sf

from acoustic import analyze_acoustic_pair


def synth_chirp_wav(f_start: float, f_end: float, dur_sec: float = 1.0, sr: int = 16000, amp: float = 0.45) -> bytes:
    n = int(dur_sec * sr)
    t = np.linspace(0.0, dur_sec, n, endpoint=False)
    # Continuous phase for exponential pitch glide (linear in semitones!)
    if abs(f_end - f_start) < 1e-6:
        phase = 2.0 * math.pi * f_start * t
    else:
        k = (f_end / f_start) ** (1.0 / dur_sec)
        phase = 2.0 * math.pi * f_start * (k ** t - 1.0) / math.log(k)
    sig = amp * (0.75 * np.sin(phase) + 0.25 * np.sin(2.0 * phase))
    # Smooth 20ms fade in/out
    fade = int(0.02 * sr)
    sig[:fade] *= np.linspace(0, 1, fade)
    sig[-fade:] *= np.linspace(1, 0, fade)
    # Add 80ms quiet room padding on both ends
    pad = np.zeros(int(0.08 * sr), dtype=np.float32)
    full = np.concatenate([pad, sig.astype(np.float32), pad])
    buf = io.BytesIO()
    sf.write(buf, full, sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def synth_silence_wav(dur_sec: float = 1.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(dur_sec * sr), dtype=np.float32), sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def synth_clipped_wav(dur_sec: float = 1.0, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, dur_sec, int(dur_sec * sr), endpoint=False)
    sig = np.clip(3.5 * np.sin(2.0 * math.pi * 220.0 * t), -1.0, 1.0).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


class TestAcousticHonesty(unittest.TestCase):
    def test_silence_returns_insufficient_evidence(self):
        rep = analyze_acoustic_pair(synth_silence_wav(), synth_chirp_wav(220, 220), lang="en")
        self.assertEqual(rep["verdict"], "insufficient_evidence")
        self.assertFalse(rep["quality"]["ok"])

    def test_no_reference_never_returns_clear(self):
        rep = analyze_acoustic_pair(synth_chirp_wav(150, 260), None, lang="ja")
        self.assertEqual(rep["verdict"], "insufficient_evidence")
        self.assertEqual(rep["pitchAnalysis"]["verdict"], "insufficient_evidence")

    def test_severe_clipping_rejected(self):
        rep = analyze_acoustic_pair(synth_clipped_wav(), synth_chirp_wav(220, 220), lang="en")
        self.assertEqual(rep["verdict"], "insufficient_evidence")
        self.assertTrue(rep["quality"]["severeClipping"])

    def test_opposite_f0_direction_must_fail_pitch_match(self):
        """MANDATORY ADVERSARIAL TEST: User 150->280Hz rising vs Ref 280->150Hz falling (same range & duration)."""
        user_rising = synth_chirp_wav(150.0, 280.0, dur_sec=1.0)
        ref_falling = synth_chirp_wav(280.0, 150.0, dur_sec=1.0)
        rep = analyze_acoustic_pair(user_rising, ref_falling, lang="ja")

        self.assertNotEqual(rep["verdict"], "clear", f"Opposite F0 contour MUST NOT be clear! got: {rep}")
        self.assertEqual(rep["verdict"], "review_suggested")
        self.assertEqual(rep["pitchAnalysis"]["verdict"], "review_suggested")
        self.assertFalse(rep["pitchAnalysis"]["directionMatch"])
        self.assertLess(rep["pitchAnalysis"]["correlation"], -0.5)
        # Duration itself IS matching (~1.0x), confirming pitch and duration are analyzed independently!
        self.assertEqual(rep["durationAnalysis"]["verdict"], "clear")

    def test_matching_f0_direction_and_duration_passes_prosody(self):
        user_falling = synth_chirp_wav(260.0, 145.0, dur_sec=1.0)
        ref_falling = synth_chirp_wav(280.0, 150.0, dur_sec=1.0)
        rep = analyze_acoustic_pair(user_falling, ref_falling, lang="ja")
        self.assertEqual(rep["verdict"], "clear")
        self.assertEqual(rep["pitchAnalysis"]["verdict"], "clear")
        self.assertTrue(rep["pitchAnalysis"]["directionMatch"])
        self.assertGreater(rep["pitchAnalysis"]["correlation"], 0.85)

    def test_minimal_pair_marks_phoneme_not_evaluated(self):
        u = synth_chirp_wav(220.0, 180.0, dur_sec=0.8)
        r = synth_chirp_wav(220.0, 180.0, dur_sec=0.8)
        rep = analyze_acoustic_pair(u, r, lang="en", drill_category="minimal_pair")
        self.assertEqual(rep["phonemeStatus"], "not_evaluated")
        self.assertIn("尚未自动判定", rep["phonemeNotice"])

    def test_internal_geminate_closure_pause_missing_must_not_pass_clear(self):
        """ADVERSARIAL GEMINATE TEST: Same total duration (1.0s) & same F0 (220Hz), but ref has 240ms internal closure gap."""
        sr = 16000
        # User: continuous 1.0s 220Hz tone
        user_cont = synth_chirp_wav(220.0, 220.0, dur_sec=1.0, sr=sr)
        # Ref: 0.38s tone + 0.24s internal silence + 0.38s tone (= 1.0s active span!)
        t1 = np.linspace(0.0, 0.38, int(0.38 * sr), endpoint=False)
        part = (0.45 * (0.75 * np.sin(2 * math.pi * 220.0 * t1) + 0.25 * np.sin(4 * math.pi * 220.0 * t1))).astype(np.float32)
        gap = np.zeros(int(0.24 * sr), dtype=np.float32)
        pad = np.zeros(int(0.08 * sr), dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, np.concatenate([pad, part, gap, part, pad]), sr, subtype="PCM_16", format="WAV")
        ref_with_gap = buf.getvalue()

        rep = analyze_acoustic_pair(user_cont, ref_with_gap, lang="ja")
        self.assertEqual(rep["verdict"], "review_suggested", f"Missing 240ms internal closure MUST NOT be clear: {rep}")
        self.assertEqual(rep["durationAnalysis"]["verdict"], "review_suggested")
        self.assertTrue(rep["durationAnalysis"]["pauseMismatch"])
        self.assertGreaterEqual(rep["durationAnalysis"]["refInternalPauseMs"], 180)


if __name__ == "__main__":
    unittest.main(verbosity=2)
