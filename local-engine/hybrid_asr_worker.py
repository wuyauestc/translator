#!/usr/bin/env python3
"""
EchoTalk Phase 2.6.1 Persistent Hybrid ASR Worker (Runs in isolated `.venv-phase26`).

First-Principles Architecture:
  - English (`en`): `Qwen3-ASR-0.6B-bf16` single-pass.
  - Japanese (`ja`):
      1. `SenseVoice-Small-int8` Dual-CTC (`ja` & `zh` tags on shared fbank features, ~90ms CPU)
         using true `encoder_out_lens` (preserving final 4 frames / ~240ms tail).
      2. High-confidence Japanese tokens (`P_JA >= 0.86`) and hiragana grammatical anchors stay locked
         (`scorable=True, uncertain=False`).
      3. Low-confidence candidate spans with positive Mandarin acoustic support are probed by `Qwen3-ASR-0.6B`.
      4. Default Strict Consensus (`extract_consensus_mandarin`): replaces a span ONLY when both complete
         Mandarin candidates match as an intact ordered string after 1-to-1 glyph normalization (preventing
         polarity/antonym inversions like 可以 vs 不可以 or 太贵 vs 太便宜).
      5. Disputed or unconfirmed low-confidence spans keep the original candidate, record both candidates,
         and mark `uncertain=True, scorable=False` with exact output character offsets and `ctc_approx_window`
         timestamps so downstream pronunciation scoring never mis-scores Chinese or uncertain audio as Japanese.
  - Mixed (`mixed`): `SenseVoice(auto)` acoustic LID + kana check on full `encoder_out_lens`.
"""

import base64
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import mlx.core as mx
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
MODELS_PHASE26_DIR = HERE / "models" / "phase26"
SENSEVOICE_DIR = Path(os.environ.get("ECHOTALK_SENSEVOICE_DIR", str(MODELS_PHASE26_DIR / "sensevoice-small-int8")))
QWEN3_ASR_DIR = Path(os.environ.get("ECHOTALK_QWEN_ASR_DIR", str(MODELS_PHASE26_DIR / "qwen3-asr-0.6b-bf16")))

RE_HAN_RUN = re.compile(r"[\u4E00-\u9FFF]+")
RE_KANA_ANY = re.compile(r"[\u3040-\u30FF]")
RE_PUNCT = re.compile(r"^[、。，,！？!?.；;\s]+$")
SIL_PAD_250MS = np.zeros(4000, dtype=np.float32)

MINI_TRAD_TO_SIMP = str.maketrans(
    "充電車開關買賣點發票價個體國會時長書見現話語頭臉過後換機師際実業東駅図書館銀鉄空港週辺予約残遅難覚練習問題確認準備資料会議",
    "充电车开关买卖点发票价个体国会时长书见现话语头脸过后换机师际实业东驿图书馆银铁空港周边预约残迟难觉练习问题确认准备资料会议",
)


def _fold_han_set(s: str) -> set[str]:
    return set("".join(RE_HAN_RUN.findall(s)).translate(MINI_TRAD_TO_SIMP))


def _longest_common_substr(a: str, b: str) -> str:
    if not a or not b:
        return ""
    m = difflib.SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b))
    return a[m.a : m.a + m.size]


def extract_consensus_mandarin(orig_ja: str, sv_zh_raw: str, qwen_raw: str) -> str | None:
    """
    Minimal Strict Cross-Architecture Consensus (Phase 2.6.1 P0-1 Default):
      - Extracts the complete Han sequence from SenseVoice-ZH and Qwen3-ASR.
      - Requires full ordered equality after 1-to-1 Traditional->Simplified glyph folding (`len >= 2`).
      - Never uses unordered character-set overlap, never truncates prefixes/suffixes (which could strip
        negations like '不'), and never falls back to a single model when the two disagree.
    """
    sv_han = "".join(RE_HAN_RUN.findall(sv_zh_raw))
    q_han = "".join(RE_HAN_RUN.findall(qwen_raw))
    if not sv_han or not q_han:
        return None
    sv_norm = sv_han.translate(MINI_TRAD_TO_SIMP)
    q_norm = q_han.translate(MINI_TRAD_TO_SIMP)
    if len(q_norm) < 2 or sv_norm != q_norm:
        return None
    return q_han


def extract_legacy_consensus_mandarin(orig_ja: str, sv_zh_raw: str, qwen_raw: str) -> str | None:
    """Retained ONLY as an experimental baseline (`consensus_mode='legacy'`) for A/B/C replay audits."""
    sv_han = "".join(RE_HAN_RUN.findall(sv_zh_raw))
    if not sv_han:
        return None
    clauses = [c.strip() for c in re.split(r"[，,。！？!?；;：:\s]+", qwen_raw) if RE_HAN_RUN.search(c)]
    if not clauses:
        return None

    sv_set = _fold_han_set(sv_han)
    best_clause = ""
    best_ov = 0
    for cl in clauses:
        ov = len(sv_set & _fold_han_set(cl))
        if ov > best_ov:
            best_ov = ov
            best_clause = cl
    if best_ov == 0:
        return None

    q_han = "".join(RE_HAN_RUN.findall(best_clause))
    if not q_han or (len(q_han) == 1 and len(sv_han) == 1):
        return None
    if best_ov == 1 and max(len(sv_han), len(q_han)) >= 4:
        return None
    if len(orig_ja) >= 2 and len(sv_han) > len(orig_ja) and sv_han.startswith(orig_ja[:2]):
        suffix = sv_han[2:]
        if len(suffix) >= 2 and suffix in q_han:
            return sv_han
    if len(sv_han) >= 2 and sv_han in q_han and (len(q_han) - len(sv_han)) <= 2:
        return sv_han
    if len(q_han) >= 2 and q_han in sv_han and (len(sv_han) - len(q_han)) <= 2:
        return q_han
    lcs = _longest_common_substr(sv_han, q_han)
    if len(lcs) >= 3 and (len(sv_han) - len(lcs)) <= 2 and (len(q_han) - len(lcs)) <= 2:
        return lcs
    return q_han


def verify_model_directories(sv_dir: Path = SENSEVOICE_DIR, qw_dir: Path = QWEN3_ASR_DIR) -> tuple[bool, str]:
    req_sv = ["model_quant.onnx", "config.yaml", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"]
    for fname in req_sv:
        fp = sv_dir / fname
        if not fp.is_file() or fp.stat().st_size == 0:
            return False, f"Missing or empty SenseVoice file: {fp}"

    cfg_path = qw_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        return False, f"Missing or empty Qwen3-ASR config: {cfg_path}"

    idx_path = qw_dir / "model.safetensors.index.json"
    if idx_path.is_file() and idx_path.stat().st_size > 0:
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            shards = set((idx_data.get("weight_map") or {}).values())
            if not shards:
                return False, f"Empty weight_map in {idx_path}"
            for sh in shards:
                sp = qw_dir / sh
                if not sp.is_file() or sp.stat().st_size == 0:
                    return False, f"Missing Qwen3-ASR weight shard: {sp}"
        except Exception as exc:
            return False, f"Invalid Qwen3-ASR index json: {exc}"
    else:
        safetensors = [p for p in qw_dir.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0]
        if not safetensors:
            return False, f"No non-empty *.safetensors weights in {qw_dir}"

    return True, "ok"


class HybridASREngine:
    def __init__(self, consensus_mode: str = "strict") -> None:
        from funasr_onnx import SenseVoiceSmall
        from qwen3_asr_mlx import Qwen3ASR

        ok, reason = verify_model_directories(SENSEVOICE_DIR, QWEN3_ASR_DIR)
        if not ok:
            raise RuntimeError(reason)

        self.consensus_mode = consensus_mode
        t0 = time.perf_counter()
        self.sv = SenseVoiceSmall(str(SENSEVOICE_DIR), batch_size=1, quantize=True)
        self.qwen = Qwen3ASR.from_pretrained(QWEN3_ASR_DIR)
        warm = np.zeros(16000, dtype=np.float32)
        _ = self.sv(warm, language="ja", use_itn=True)
        _ = self.qwen.transcribe(warm)
        mx.clear_cache()
        self.load_ms = round((time.perf_counter() - t0) * 1000, 1)

    def _run_ctc_on_feats(self, feats: np.ndarray, feats_len: np.ndarray, lang: str) -> tuple[np.ndarray, np.ndarray, str]:
        lid, tnid = self.sv.read_tags(lang, "withitn")
        logits, encoded_lengths = self.sv.infer(
            feats, feats_len, np.array(lid, dtype=np.int32), np.array(tnid, dtype=np.int32)
        )
        T = int(encoded_lengths[0].item())
        x = logits[0, :T, :]
        mxv = np.max(x, axis=-1, keepdims=True)
        probs = np.exp(x - mxv)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ids = np.argmax(x, axis=-1)
        pmax = probs[np.arange(T), ids]
        lang_tag = self.sv.tokenizer.decode([int(ids[0])]) if T > 0 else ""
        return ids, pmax, lang_tag

    def _transcribe_en(self, wf: np.ndarray) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        res = self.qwen.transcribe(wf)
        mx.clear_cache()
        return (res.text or "").strip(), {
            "route": "en_qwen3_asr_0.6b",
            "detectedLang": res.language,
            "qwenMs": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _transcribe_ja_consensus(
        self,
        wf: np.ndarray,
        sr: int = 16000,
        pre_feats: tuple[np.ndarray, np.ndarray] | None = None,
        consensus_mode: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        mode = consensus_mode or getattr(self, "consensus_mode", "strict")
        consensus_fn = extract_legacy_consensus_mandarin if mode == "legacy" else extract_consensus_mandarin

        t0 = time.perf_counter()
        feats, feats_len = pre_feats if pre_feats is not None else self.sv.extract_feat([wf])
        ids_ja, pmax_ja, _ = self._run_ctc_on_feats(feats, feats_len, "ja")
        ids_zh, pmax_zh, _ = self._run_ctc_on_feats(feats, feats_len, "zh")
        T = len(ids_ja)
        t_sv = (time.perf_counter() - t0) * 1000

        toks: list[dict[str, Any]] = []
        t = 4
        while t < T:
            tid = int(ids_ja[t])
            if tid == self.sv.blank_id:
                t += 1
                continue
            te = t + 1
            while te < T and int(ids_ja[te]) == tid:
                te += 1
            toks.append({
                "f0": t,
                "f1": te,
                "t0": (t - 4) * 0.06,
                "t1": (te - 4) * 0.06,
                "text": self.sv.tokenizer.decode([tid]),
                "pja": float(np.max(pmax_ja[t:te])),
            })
            t = te

        if not toks:
            res = self.qwen.transcribe(wf)
            mx.clear_cache()
            return (res.text or "").strip(), {"route": "ja_fallback_qwen", "svMs": round(t_sv, 1)}

        # Frozen Phase 2.6 acoustic confidence thresholds (no post-hoc tuning on the 36 dev clips)
        n = len(toks)
        in_dip = [False] * n
        for idx, tk in enumerate(toks):
            if RE_PUNCT.match(tk["text"]):
                continue
            is_pure_hira = all("\u3040" <= c <= "\u309F" for c in tk["text"])
            if tk["pja"] < 0.86 and not (is_pure_hira and tk["pja"] >= 0.78):
                in_dip[idx] = True

        changed = True
        while changed:
            changed = False
            for idx in range(n):
                if in_dip[idx] or RE_PUNCT.match(toks[idx]["text"]):
                    continue
                tx = toks[idx]["text"]
                if all("\u3040" <= c <= "\u309F" for c in tx):
                    continue
                is_kata = any("\u30A0" <= c <= "\u30FF" for c in tx)
                if (toks[idx]["pja"] < 0.965 or is_kata) and (
                    (idx > 0 and in_dip[idx - 1]) or (idx + 1 < n and in_dip[idx + 1])
                ):
                    in_dip[idx] = True
                    changed = True

        out_pieces: list[str] = []
        segments: list[dict[str, Any]] = []
        slots_detail: list[dict[str, Any]] = []
        replaced_spans: list[dict[str, Any]] = []
        char_cursor = 0
        probe_cnt = 0
        t_qw0 = time.perf_counter()
        i = 0

        while i < n:
            if not in_dip[i]:
                j = i + 1
                while j < n and not in_dip[j]:
                    j += 1
                ja_chunk = "".join(toks[k]["text"] for k in range(i, j))
                c_start = char_cursor
                c_end = c_start + len(ja_chunk)
                out_pieces.append(ja_chunk)
                char_cursor = c_end
                stripped_chunk = ja_chunk.strip()
                if stripped_chunk and not RE_PUNCT.match(stripped_chunk):
                    dur_est = max(0.06, round(toks[j - 1]["t1"] - toks[i]["t0"], 2))
                    is_short = dur_est < 0.24 or len(RE_PUNCT.sub("", stripped_chunk)) == 0
                    segments.append({
                        "start": round(toks[i]["t0"], 2),
                        "end": round(toks[j - 1]["t1"], 2),
                        "charStart": c_start,
                        "charEnd": c_end,
                        "text": ja_chunk,
                        "lang": "ja",
                        "source": "sensevoice_ja_ctc",
                        "boundaryKind": "ctc_approx_window",
                        "uncertain": is_short,
                        "scorable": not is_short,
                    })
                i = j
                continue

            j = i
            while j < n and in_dip[j]:
                j += 1
            span_txt = "".join(toks[k]["text"] for k in range(i, j))
            min_pja = min(toks[k]["pja"] for k in range(i, j))
            f_s = max(4, toks[i - 1]["f1"] if i > 0 else toks[i]["f0"] - 3)
            f_e = min(T, toks[j]["f0"] if j < n else toks[j - 1]["f1"] + 3)
            if f_e <= f_s:
                f_s, f_e = toks[i]["f0"], toks[j - 1]["f1"]

            ja_act = [float(pmax_ja[f]) for f in range(f_s, f_e) if int(ids_ja[f]) != self.sv.blank_id]
            zh_act = [float(pmax_zh[f]) for f in range(f_s, f_e) if int(ids_zh[f]) != self.sv.blank_id]
            m_ja = float(np.mean(ja_act)) if ja_act else 0.0
            m_zh = float(np.mean(zh_act)) if zh_act else 0.0

            zh_pieces, prev = [], -1
            for f in range(f_s, f_e):
                tid = int(ids_zh[f])
                if tid != self.sv.blank_id and tid != prev:
                    zh_pieces.append(self.sv.tokenizer.decode([tid]))
                prev = tid
            sv_zh_txt = "".join(zh_pieces).strip()
            sv_han = "".join(RE_HAN_RUN.findall(sv_zh_txt))

            has_katakana = any("\u30A0" <= ch <= "\u30FF" for ch in span_txt)
            is_long_loanword = all(("\u30A0" <= c <= "\u30FF") or c == "ー" for c in span_txt) and len(span_txt) >= 5
            suspect = (
                bool(sv_han)
                and not (sv_han == span_txt and (m_zh - m_ja) < 0.0)
                and (
                    (m_zh - m_ja >= -0.15 and m_zh >= 0.38)
                    or (has_katakana and min_pja < 0.78 and m_zh >= 0.28 and not is_long_loanword)
                )
            )

            l_sec = max(0.0, (f_s - 4) * 0.06)
            r_sec = min(len(wf) / sr, (f_e - 4) * 0.06 + 0.06)
            if r_sec <= l_sec + 0.12:
                l_sec = max(0.0, toks[i]["t0"] - 0.08)
                r_sec = min(len(wf) / sr, toks[j - 1]["t1"] + 0.12)

            chosen = None
            qtxt = ""
            q_lang = ""
            if suspect:
                probe_cnt += 1
                padded_clip = np.concatenate([SIL_PAD_250MS, wf[int(l_sec * sr) : int(r_sec * sr)], SIL_PAD_250MS])
                qr = self.qwen.transcribe(padded_clip)
                qtxt = (qr.text or "").strip()
                q_lang = qr.language or ""
                if q_lang == "Chinese":
                    chosen = consensus_fn(span_txt, sv_zh_txt, qtxt)

            if chosen:
                if mode == "legacy":
                    if out_pieces and len(out_pieces[-1]) == 1 and chosen.startswith(out_pieces[-1]):
                        chosen = chosen[1:]
                    if j < n and len(toks[j]["text"]) == 1 and chosen.endswith(toks[j]["text"]):
                        chosen = chosen[:-1]
                final_sp = chosen or span_txt
                c_start = char_cursor
                c_end = c_start + len(final_sp)
                out_pieces.append(final_sp)
                char_cursor = c_end
                src_tag = "strict_consensus_zh" if mode != "legacy" else "legacy_consensus_zh"
                rep_entry = {
                    "ja": span_txt,
                    "svZh": sv_zh_txt,
                    "qwenZh": qtxt,
                    "chosen": final_sp,
                    "charStart": c_start,
                    "charEnd": c_end,
                    "approxStartSec": round(l_sec, 2),
                    "approxEndSec": round(r_sec, 2),
                    "source": src_tag,
                    "uncertain": False,
                }
                replaced_spans.append(rep_entry)
                slots_detail.append(rep_entry)
                segments.append({
                    "start": round(l_sec, 2),
                    "end": round(r_sec, 2),
                    "charStart": c_start,
                    "charEnd": c_end,
                    "text": final_sp,
                    "lang": "zh",
                    "source": src_tag,
                    "boundaryKind": "ctc_approx_window",
                    "jaCandidate": span_txt,
                    "zhCandidate": final_sp,
                    "uncertain": False,
                    "scorable": False,
                })
            else:
                c_start = char_cursor
                c_end = c_start + len(span_txt)
                out_pieces.append(span_txt)
                char_cursor = c_end
                # If both models saw Chinese/Mandarin evidence or disagreed on a suspect slot, mark uncertain & non-scorable!
                is_disputed_zh = bool(suspect and (q_lang == "Chinese" or (m_zh > m_ja and len(sv_han) >= 2)))
                is_uncertain_slot = bool(is_disputed_zh or min_pja < 0.75)
                src_tag = "disputed_code_switch" if is_disputed_zh else "low_conf_ja_ctc"
                if suspect:
                    slots_detail.append({
                        "ja": span_txt,
                        "svZh": sv_zh_txt,
                        "qwenZh": qtxt,
                        "chosen": None,
                        "charStart": c_start,
                        "charEnd": c_end,
                        "approxStartSec": round(l_sec, 2),
                        "approxEndSec": round(r_sec, 2),
                        "source": src_tag,
                        "uncertain": True,
                    })
                segments.append({
                    "start": round(l_sec, 2),
                    "end": round(r_sec, 2),
                    "charStart": c_start,
                    "charEnd": c_end,
                    "text": span_txt,
                    "lang": "uncertain" if is_disputed_zh else "ja",
                    "source": src_tag,
                    "boundaryKind": "ctc_approx_window",
                    "jaCandidate": span_txt,
                    "zhCandidate": qtxt or sv_zh_txt if suspect else "",
                    "uncertain": is_uncertain_slot,
                    "scorable": not is_uncertain_slot,
                })
            i = j

        if probe_cnt > 0:
            mx.clear_cache()
        t_qw = (time.perf_counter() - t_qw0) * 1000
        return "".join(out_pieces), {
            "route": "ja_dual_ctc_qwen_consensus",
            "consensusMode": mode,
            "svMs": round(t_sv, 1),
            "qwenMs": round(t_qw, 1),
            "probes": probe_cnt,
            "replaced": replaced_spans,
            "slots": slots_detail,
            "segments": segments,
        }

    def transcribe(self, wf_16k: np.ndarray, target_lang: str, consensus_mode: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        if len(wf_16k) < 1600:
            return {"ok": True, "text": "", "route": "too_short", "latencyMs": 0.0, "segments": []}

        lang = (target_lang or "en").strip().lower()
        if lang == "en":
            txt, meta = self._transcribe_en(wf_16k)
        elif lang == "ja":
            txt, meta = self._transcribe_ja_consensus(wf_16k, 16000, consensus_mode=consensus_mode)
        else:
            feats, feats_len = self.sv.extract_feat([wf_16k])
            ids_auto, _, lid_tag = self._run_ctc_on_feats(feats, feats_len, "auto")
            T = len(ids_auto)
            auto_pieces, prev = [], -1
            for f in range(4, T):
                tid = int(ids_auto[f])
                if tid != self.sv.blank_id and tid != prev:
                    auto_pieces.append(self.sv.tokenizer.decode([tid]))
                prev = tid
            auto_txt = "".join(auto_pieces)
            if "<|ja|>" in lid_tag or RE_KANA_ANY.search(auto_txt):
                txt, meta = self._transcribe_ja_consensus(
                    wf_16k, 16000, pre_feats=(feats, feats_len), consensus_mode=consensus_mode
                )
                meta["mixedDetected"] = "ja"
            else:
                txt, meta = self._transcribe_en(wf_16k)
                meta["mixedDetected"] = "en_or_zh"

        meta["latencyMs"] = round((time.perf_counter() - t0) * 1000, 1)
        proc = psutil.Process(os.getpid())
        meta["workerMemoryMb"] = {
            "rssMb": round(proc.memory_info().rss / (1024 * 1024), 1),
            "metalActiveMb": round(mx.get_active_memory() / (1024 * 1024), 1),
            "metalPeakMb": round(mx.get_peak_memory() / (1024 * 1024), 1),
        }
        return {"ok": True, "text": txt, **meta}


def main() -> int:
    consensus_mode = os.environ.get("ECHOTALK_CONSENSUS_MODE", "strict").strip().lower() or "strict"
    try:
        engine = HybridASREngine(consensus_mode=consensus_mode)
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "ready": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1

    sys.stdout.write(
        json.dumps({"ok": True, "ready": True, "loadMs": engine.load_ms, "consensusMode": consensus_mode}, ensure_ascii=False) + "\n"
    )
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd", "transcribe")
            if cmd == "ping":
                resp = {"ok": True, "pong": True}
            elif cmd == "shutdown":
                sys.stdout.write(json.dumps({"ok": True, "bye": True}) + "\n")
                sys.stdout.flush()
                return 0
            else:
                pcm_b64 = req.get("pcmFloat32Base64", "")
                target_lang = req.get("targetLang", "en")
                c_mode = req.get("consensusMode") or None
                raw = base64.b64decode(pcm_b64)
                wf = np.frombuffer(raw, dtype=np.float32).copy()
                resp = engine.transcribe(wf, target_lang, consensus_mode=c_mode)
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
