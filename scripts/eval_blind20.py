#!/usr/bin/env python3
"""
EchoTalk Dedicated 20-Clip Held-Out Blind-Test Evaluator (`b01`..`b20`).

Design rules (Phase 2.6.2 Freeze):
  - Strictly isolated from the 36-item dev set (`local-engine/human_corpus/blind20/`).
  - Never uses cue prompts from `manifest.json` as references — requires human-transcribed
    `references.tsv` (`id \t group \t lang \t spoken_with_zh_in_brackets \t meaning`) filled BEFORE viewing ASR outputs.
  - Parses 0, 1, or multiple `[中文]` spans per utterance and scores EVERY Chinese span independently:
      * `primary_retained`: present in primary `verbatimTranscript` (exact or 1-to-1 Traditional->Simplified glyph fold)
      * `candidate_only`: absent from primary `verbatimTranscript`, but captured in sidecar `zhCandidate` / `slots`
      * `wrong_replacement`: worker auto-replaced a `replacedSpans` slot with non-matching Chinese
      * `missed`: absent from both primary transcript and sidecar candidates
  - Explicitly routes by each item's `lang` (`ja` or `en`) using the frozen product configuration (`hybrid-phase26`).
  - Scores `pure_en` with full English WER (counting unexpected CJK intrusions as token errors) and `pure_ja` with CER.
  - Never returns `ok=True` if any `b01..b20` WAV or reference is missing or if any group metric is unscored (`None`).
  - Does NOT feed human references or sidecar-only `zhCandidate` probes to the live mentor LLM; when WAV-only ASR
    is run (default), explicitly reports `mentorReplyStatus = "NOT_TESTED"`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "local-engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "local-engine"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import asr_eval
from blind20_record import CORPUS as DEFAULT_BLIND20_DIR, PROMPTS as BLIND20_PLANNED

EXPECTED_IDS = [f"b{i:02d}" for i in range(1, 21)]
PLANNED_GROUP_COUNTS = {"ja_zh": 8, "pure_ja": 6, "en_zh": 4, "pure_en": 2}
RE_BRACKET_SPAN = re.compile(r"\[([^\[\]]+)\]")


def parse_bracketed_reference(annotated: str, base_lang: str) -> tuple[str, list[tuple[str, str]], list[str]]:
    """
    Parse `spoken_with_zh_in_brackets` such as:
      "今日は [临时有事] なので、[改天] にしましょう。"
    Returns:
      - clean_expected: "今日は 临时有事 なので、改天 にしましょう。"
      - parts: [("ja", "今日は"), ("zh", "临时有事"), ("ja", "なので、"), ("zh", "改天"), ("ja", "にしましょう。")]
      - zh_spans: ["临时有事", "改天"]  (each scored independently!)
    """
    raw = (annotated or "").strip()
    if not raw:
        return "", [], []

    parts: list[tuple[str, str]] = []
    zh_spans: list[str] = []
    clean_pieces: list[str] = []
    cursor = 0
    tgt = "ja" if base_lang == "ja" else "en"

    for m in RE_BRACKET_SPAN.finditer(raw):
        if m.start() > cursor:
            seg = raw[cursor : m.start()]
            clean_pieces.append(seg)
            if seg.strip():
                parts.append((tgt, seg.strip()))
        zh_txt = m.group(1).strip()
        if zh_txt:
            clean_pieces.append(zh_txt)
            parts.append(("zh", zh_txt))
            zh_spans.append(zh_txt)
        cursor = m.end()

    if cursor < len(raw):
        tail = raw[cursor:]
        clean_pieces.append(tail)
        if tail.strip():
            parts.append((tgt, tail.strip()))

    clean_expected = "".join(clean_pieces).strip()
    if not parts and clean_expected:
        parts = [(tgt, clean_expected)]
    return clean_expected, parts, zh_spans


def load_blind20_references(refs_path: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    if not refs_path.exists():
        return {}, [f"references_tsv_missing: {refs_path}"]

    out: dict[str, dict[str, Any]] = {}
    with refs_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            pid = (row.get("id") or "").strip()
            if not pid:
                continue
            group = (row.get("group") or "").strip()
            lang = (row.get("lang") or "").strip()
            annotated = (row.get("spoken_with_zh_in_brackets") or "").strip()
            meaning = (row.get("meaning") or "").strip()
            if lang not in ("ja", "en"):
                errors.append(f"{pid}: invalid lang {lang!r}")
            if group not in ("ja_zh", "pure_ja", "en_zh", "pure_en"):
                errors.append(f"{pid}: invalid group {group!r}")
            if not annotated:
                errors.append(f"{pid}: blank spoken_with_zh_in_brackets in references.tsv")
            clean_exp, parts, zh_spans = parse_bracketed_reference(annotated, lang or "ja")
            out[pid] = {
                "id": pid,
                "group": group,
                "lang": lang,
                "annotatedReference": annotated,
                "expected": clean_exp,
                "parts": parts,
                "zhSpans": zh_spans,
                "meaning": meaning,
            }
    return out, errors


def evaluate_single_blind_item(ref_item: dict[str, Any], asr_out: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    """Score one blind-test item against its human-annotated bracketed reference."""
    pid = ref_item["id"]
    group = ref_item["group"]
    lang = ref_item["lang"]
    expected = ref_item["expected"]
    parts = ref_item["parts"]
    zh_spans: list[str] = ref_item["zhSpans"]

    verbatim = (asr_out.get("verbatimTranscript") or "").strip()
    segments = asr_out.get("segments") or []
    replaced = asr_out.get("replacedSpans") or []

    # Collect sidecar-only Chinese probe candidates (NEVER treated as primary verbatim hits!)
    candidate_probes: list[str] = []
    for seg in segments:
        zc = (seg.get("zhCandidate") or "").strip()
        if zc and seg.get("lang") != "zh":
            candidate_probes.append(zc)
    candidate_blob = " | ".join(candidate_probes)

    # Evaluate each bracketed Chinese span independently!
    span_outcomes: list[dict[str, Any]] = []
    norm_replaced_chosen = [asr_eval.strip_punct(asr_eval.normalize_trad_glyphs(r.get("chosen") or "")) for r in replaced if r.get("chosen")]

    for idx, z_span in enumerate(zh_spans, start=1):
        tier_primary, dist_primary = asr_eval.classify_zh_target_match(z_span, verbatim)
        tier_cand, _ = asr_eval.classify_zh_target_match(z_span, candidate_blob) if candidate_blob else ("missed_or_assimilated", None)
        if tier_primary in ("exact_simplified", "trad_glyph_normalized"):
            outcome = "primary_retained"
        elif tier_cand in ("exact_simplified", "trad_glyph_normalized"):
            outcome = "candidate_only"
        else:
            outcome = "missed"
        span_outcomes.append({
            "spanIndex": idx,
            "targetZh": z_span,
            "outcome": outcome,
            "primaryMatchTier": tier_primary,
            "primaryEditDist": dist_primary,
            "candidateMatchTier": tier_cand,
        })

    # Check for erroneous automatic replacements (`replacedSpans` whose chosen text matches NONE of the reference zh_spans)
    norm_targets = [asr_eval.strip_punct(asr_eval.normalize_trad_glyphs(z)) for z in zh_spans]
    wrong_replacements: list[dict[str, Any]] = []
    for rep in replaced:
        chosen_raw = (rep.get("chosen") or "").strip()
        if not chosen_raw:
            continue
        c_fold = asr_eval.strip_punct(asr_eval.normalize_trad_glyphs(chosen_raw))
        if not any(c_fold == t for t in norm_targets):
            wrong_replacements.append({
                "jaOrig": rep.get("ja"),
                "chosen": chosen_raw,
                "svZh": rep.get("svZh"),
                "qwenZh": rep.get("qwenZh"),
            })

    # Context WER/CER via calibrated `evaluate_asr_case` (passing joined zh for backward compat, while `parts` excises ALL zh slots!)
    joined_zh = " ".join(zh_spans)
    base_metrics = asr_eval.evaluate_asr_case(group, expected, parts, joined_zh, verbatim)

    if group in ("pure_ja", "pure_en"):
        pure_zh_fp = bool(
            base_metrics.get("pureJaZhFalsePositive")
            or base_metrics.get("pureEnZhFalsePositive")
            or len(replaced) > 0
            or any(s.get("lang") == "zh" for s in segments)
        )
    else:
        pure_zh_fp = False

    context_metric_present = (
        (group == "ja_zh" and base_metrics["jaContextCER"] is not None)
        or (group == "en_zh" and base_metrics["enContextWER"] is not None)
        or (group == "pure_ja" and base_metrics["pureJaCER"] is not None)
        or (group == "pure_en" and base_metrics["pureEnWER"] is not None)
    )

    return {
        "id": pid,
        "group": group,
        "lang": lang,
        "annotatedReference": ref_item["annotatedReference"],
        "humanMeaningNote": ref_item["meaning"],
        "verbatimTranscript": verbatim,
        "asrBackend": asr_out.get("asrBackend"),
        "latencyMs": round(latency_ms, 1),
        "zhSpanCount": len(zh_spans),
        "zhSpanOutcomes": span_outcomes,
        "candidateProbes": candidate_probes,
        "replacedSpans": replaced,
        "wrongReplacements": wrong_replacements,
        "jaContextCER": base_metrics["jaContextCER"],
        "jaContextRecall": base_metrics["jaContextRecall"],
        "enContextWER": base_metrics["enContextWER"],
        "enContextRecall": base_metrics["enContextRecall"],
        "pureJaCER": base_metrics["pureJaCER"],
        "pureEnWER": base_metrics["pureEnWER"],
        "pureEnRecall": base_metrics["pureEnRecall"],
        "pureLangZhFalsePositive": pure_zh_fp,
        "contextMetricPresent": context_metric_present,
        "manualSemanticAudit": {
            "status": "REQUIRED_HUMAN_CHECK",
            "checkPolarity": None,
            "checkObjectEntity": None,
            "checkTime": None,
            "checkQuantity": None,
            "primaryMeaningPreserved": None,
        },
        "mentorReplyStatus": "NOT_TESTED",
    }


def evaluate_blind20_corpus(
    corpus_dir: Path = DEFAULT_BLIND20_DIR,
    transcribe_fn=None,
) -> dict[str, Any]:
    """
    Execute the one-shot blind-20 evaluation once all 20 WAVs and `references.tsv` entries are complete.
    `transcribe_fn(wav_bytes: bytes, lang: str) -> dict` defaults to frozen `ModelHub.transcribe_pcm16_or_wav(..., 'hybrid-phase26')`.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    refs_map, ref_errors = load_blind20_references(corpus_dir / "references.tsv")
    manifest_path = corpus_dir / "manifest.json"
    recs = {}
    if manifest_path.exists():
        recs = json.loads(manifest_path.read_text(encoding="utf-8")).get("recordings") or {}

    missing_wavs: list[str] = []
    missing_refs: list[str] = []
    ready_items: list[tuple[dict[str, Any], Path]] = []

    for pid in EXPECTED_IDS:
        wav_meta = recs.get(pid)
        wav_path = (corpus_dir / wav_meta["wavFile"]) if (wav_meta and wav_meta.get("wavFile")) else (corpus_dir / f"{pid}.wav")
        if not wav_path.exists() or wav_path.stat().st_size <= 44:
            missing_wavs.append(pid)
        ref = refs_map.get(pid)
        if not ref or not ref.get("expected"):
            missing_refs.append(pid)
        if pid not in missing_wavs and pid not in missing_refs and ref:
            ready_items.append((ref, wav_path))

    blocking_errors = list(ref_errors)
    if missing_wavs:
        blocking_errors.append(f"missing_wav_recordings ({len(missing_wavs)}/20): {missing_wavs}")
    if missing_refs:
        blocking_errors.append(f"missing_human_references ({len(missing_refs)}/20): {missing_refs}")

    if blocking_errors:
        return {
            "ok": False,
            "evaluationComplete": False,
            "plannedTotal": 20,
            "readyCount": len(ready_items),
            "missingWavs": missing_wavs,
            "missingReferences": missing_refs,
            "errors": blocking_errors,
            "mentorReplyEvaluation": "NOT_TESTED",
        }

    owned_hub = None
    if transcribe_fn is None:
        import server

        owned_hub = server.ModelHub()
        # Warm once on 1s silence before timed pass
        import io
        import numpy as np
        import soundfile as sf

        sil = io.BytesIO()
        sf.write(sil, np.zeros(16000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
        owned_hub.transcribe_pcm16_or_wav(sil.getvalue(), "ja", "hybrid-phase26")
        transcribe_fn = lambda wb, lg: owned_hub.transcribe_pcm16_or_wav(wb, lg, "hybrid-phase26")

    items_out: list[dict[str, Any]] = []
    try:
        for ref, wav_path in ready_items:
            wav_bytes = wav_path.read_bytes()
            t0 = time.perf_counter()
            asr_res = transcribe_fn(wav_bytes, ref["lang"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            items_out.append(evaluate_single_blind_item(ref, asr_res, elapsed_ms))
    finally:
        if owned_hub is not None:
            owned_hub.hybrid_asr.shutdown()

    unscored_ids = [it["id"] for it in items_out if not it["contextMetricPresent"]]
    if unscored_ids:
        blocking_errors.append(f"missing_context_metric_for_ids: {unscored_ids}")

    # Group summaries with explicit numerators / denominators
    group_summaries: dict[str, Any] = {}
    for grp, planned_n in PLANNED_GROUP_COUNTS.items():
        g_items = [it for it in items_out if it["group"] == grp]
        all_spans = [sp for it in g_items for sp in it["zhSpanOutcomes"]]
        wrong_reps = [wr for it in g_items for wr in it["wrongReplacements"]]
        summary: dict[str, Any] = {
            "plannedClips": planned_n,
            "actualClips": len(g_items),
        }
        if grp in ("ja_zh", "en_zh"):
            prim_hits = sum(1 for sp in all_spans if sp["outcome"] == "primary_retained")
            cand_only = sum(1 for sp in all_spans if sp["outcome"] == "candidate_only")
            missed_cnt = sum(1 for sp in all_spans if sp["outcome"] == "missed")
            summary.update({
                "totalAnnotatedZhSpans": len(all_spans),
                "primaryRetainedSpans": f"{prim_hits}/{len(all_spans)}",
                "primaryRetainedCount": prim_hits,
                "candidateOnlySpans": f"{cand_only}/{len(all_spans)}",
                "candidateOnlyCount": cand_only,
                "missedSpans": f"{missed_cnt}/{len(all_spans)}",
                "missedCount": missed_cnt,
                "wrongReplacementCount": len(wrong_reps),
            })
            if grp == "ja_zh":
                vals = [it["jaContextCER"] for it in g_items if it["jaContextCER"] is not None]
                recs_v = [it["jaContextRecall"] for it in g_items if it["jaContextRecall"] is not None]
                summary["avgJaContextCER"] = round(sum(vals) / len(vals), 3) if vals else None
                summary["avgJaContextRecall"] = round(sum(recs_v) / len(recs_v), 3) if recs_v else None
            else:
                vals = [it["enContextWER"] for it in g_items if it["enContextWER"] is not None]
                recs_v = [it["enContextRecall"] for it in g_items if it["enContextRecall"] is not None]
                summary["avgEnContextWER"] = round(sum(vals) / len(vals), 3) if vals else None
                summary["avgEnContextRecall"] = round(sum(recs_v) / len(recs_v), 3) if recs_v else None
        elif grp == "pure_ja":
            vals = [it["pureJaCER"] for it in g_items if it["pureJaCER"] is not None]
            fps = sum(1 for it in g_items if it["pureLangZhFalsePositive"])
            summary.update({
                "avgPureJaCER": round(sum(vals) / len(vals), 3) if vals else None,
                "zhFalsePositives": f"{fps}/{len(g_items)}",
                "zhFalsePositiveCount": fps,
                "wrongReplacementCount": len(wrong_reps),
            })
        elif grp == "pure_en":
            vals = [it["pureEnWER"] for it in g_items if it["pureEnWER"] is not None]
            fps = sum(1 for it in g_items if it["pureLangZhFalsePositive"])
            summary.update({
                "avgPureEnWER": round(sum(vals) / len(vals), 3) if vals else None,
                "zhFalsePositives": f"{fps}/{len(g_items)}",
                "zhFalsePositiveCount": fps,
                "wrongReplacementCount": len(wrong_reps),
            })
        group_summaries[grp] = summary

    all_ok = (len(blocking_errors) == 0) and (len(items_out) == 20)
    return {
        "ok": all_ok,
        "evaluationComplete": all_ok,
        "frozenEngine": "hybrid-phase26 (explicit ja/en routing)",
        "plannedTotal": 20,
        "evaluatedCount": len(items_out),
        "mentorReplyEvaluation": "NOT_TESTED (WAV-only ASR blind evaluation; human semantic audit required on all 20 items)",
        "manualSemanticAuditStatus": "PENDING_HUMAN_VERIFICATION (check polarity, entity/object, time, quantity on all 20 items)",
        "errors": blocking_errors,
        "groups": group_summaries,
        "items": items_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate sealed 20-item blind human corpus (b01..b20).")
    ap.add_argument("--dir", default=str(DEFAULT_BLIND20_DIR), help="Path to blind20 directory")
    ap.add_argument("--out", default="", help="Optional path to save JSON report")
    args = ap.parse_args()

    cdir = Path(args.dir).resolve()
    rep = evaluate_blind20_corpus(cdir)
    out_file = Path(args.out).resolve() if args.out else (cdir / "blind20_eval_report.json")
    if cdir.exists():
        out_file.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
