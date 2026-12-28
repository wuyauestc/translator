import unittest

from asr_eval import classify_zh_target_match, evaluate_asr_case, summarize_asr_corpus


SAMPLE_CORPUS = [
    ("ja_zh", "すみません、洗手间はどこですか？", [("ja", "すみません"), ("zh", "洗手间"), ("ja", "はどこですか")], "洗手间"),
    ("ja_zh", "来週の旅行、まだ 没订酒店 です。", [("ja", "来週の旅行、まだ"), ("zh", "没订酒店"), ("ja", "です")], "没订酒店"),
    ("ja_zh", "日本語の敬語、本当に 很难学 ですね。", [("ja", "日本語の敬語、本当に"), ("zh", "很难学"), ("ja", "ですね")], "很难学"),
    ("en_zh", "The air conditioner in my room is 坏了.", [("en", "The air conditioner in my room is"), ("zh", "坏了")], "坏了"),
    ("en_zh", "I need to extend my 签证 next month.", [("en", "I need to extend my"), ("zh", "签证"), ("en", "next month")], "签证"),
    ("pure_ja", "新幹線で京都へ向かいます。", [("ja", "新幹線で京都へ向かいます")], ""),
    ("pure_ja", "具体的な計画を教えてください。", [("ja", "具体的な計画を教えてください")], ""),
    ("pure_ja", "予約の確認をお願いします。", [("ja", "予約の確認をお願いします")], ""),
]


class TestASREvaluationMetrics(unittest.TestCase):
    def _eval_with_outputs(self, outputs: list[str]) -> dict:
        cases = [
            evaluate_asr_case(group, expected, parts, zh_target, hyp)
            for (group, expected, parts, zh_target), hyp in zip(SAMPLE_CORPUS, outputs)
        ]
        return summarize_asr_corpus(cases)

    def test_tiered_chinese_distinction_without_conflation(self):
        # 1. Exact Simplified
        tier1, d1 = classify_zh_target_match("太小了", "この靴は少し太小了と思います。")
        self.assertEqual(tier1, "exact_simplified")
        self.assertEqual(d1, 0)

        # 2. Pure Traditional->Simplified glyph normalization ('很難學' -> '很难学')
        tier2, d2 = classify_zh_target_match("很难学", "日本語の敬語、本当に很難學ですね。")
        self.assertEqual(tier2, "trad_glyph_normalized")
        self.assertEqual(d2, 0)

        # 3. Homophone 1-char typo ('沒定酒店' -> '没定酒店' != '没订酒店') MUST stay distinct from glyph hit!
        tier3, d3 = classify_zh_target_match("没订酒店", "来週の旅行、まだ沒定酒店です。")
        self.assertEqual(tier3, "near_1char_typo")
        self.assertEqual(d3, 1)

    def test_degenerate_1_all_empty_rejected(self):
        rep = self._eval_with_outputs([""] * len(SAMPLE_CORPUS))
        self.assertFalse(rep["integrityGatePassed"])
        self.assertTrue(any("non_empty_rate_too_low" in f for f in rep["gateFailures"]))

    def test_degenerate_2_constant_single_sentence_rejected(self):
        rep = self._eval_with_outputs(["ありがとう"] * len(SAMPLE_CORPUS))
        self.assertFalse(rep["integrityGatePassed"])
        self.assertTrue(any("constant_or_collapsed_outputs" in f for f in rep["gateFailures"]))

    def test_degenerate_3_only_chinese_keywords_without_context_rejected(self):
        # Exact attack that previously tricked substring-only retention into 100% pass!
        outputs = [
            "洗手间",
            "没订酒店",
            "很难学",
            "坏了",
            "签证",
            "新幹線で京都へ向かいます。",
            "具体的な計画を教えてください。",
            "予約の確認をお願いします。",
        ]
        rep = self._eval_with_outputs(outputs)
        self.assertFalse(rep["integrityGatePassed"])
        self.assertTrue(any("en_context_degraded" in f for f in rep["gateFailures"]))
        self.assertTrue(any("ja_context_degraded" in f for f in rep["gateFailures"]))

    def test_degenerate_4_missing_all_chinese_segments_rejected(self):
        outputs = [
            "すみません、トイレはどこですか？",
            "来週の旅行、まだホテル予約してないです。",
            "日本語の敬語、本当に難しいですね。",
            "The air conditioner in my room is broken.",
            "I need to extend my visa next month.",
            "新幹線で京都へ向かいます。",
            "具体的な計画を教えてください。",
            "予約の確認をお願いします。",
        ]
        rep = self._eval_with_outputs(outputs)
        self.assertFalse(rep["integrityGatePassed"])
        self.assertIn("zero_chinese_bridge_retention", rep["gateFailures"])

    def test_degenerate_5_pure_japanese_all_outputting_chinese_rejected(self):
        # Exact attack where "我今天去公园" lacked SC_ONLY_CHARS / RE_ZH_GRAMMAR and tricked pureJaUnpollutedRate!
        outputs = [
            "すみません、洗手间はどこですか？",
            "来週の旅行、まだ没订酒店です。",
            "日本語の敬語、本当に很难学ですね。",
            "The air conditioner in my room is 坏了.",
            "I need to extend my 签证 next month.",
            "我今天去公园",
            "我今天去公园",
            "我今天去公园",
        ]
        rep = self._eval_with_outputs(outputs)
        self.assertFalse(rep["integrityGatePassed"])
        self.assertTrue(any("pure_ja_transcription_degraded" in f for f in rep["gateFailures"]))

    def test_realistic_good_outputs_pass_integrity_gate(self):
        outputs = [
            "すみません、西手間はどこですか？",
            "来週の旅行、まだ沒定酒店です。",
            "日本語の敬語、本当に很難學ですね。",
            "The air conditioner in my room is 坏了.",
            "I need to extend my 签证 next month.",
            "新幹線で京都へ向かいます。",
            "具体的な計画を教えてください。",
            "予約の確認をお願いします。",
        ]
        rep = self._eval_with_outputs(outputs)
        self.assertTrue(rep["integrityGatePassed"], f"Unexpected gate failure: {rep}")
        self.assertEqual(rep["jaZh"]["verbatimSimplifiedHits"], 0)
        self.assertEqual(rep["jaZh"]["glyphNormalizedHits"], 1)
        # Both '西手間' (->'西手间' vs '洗手间') and '沒定酒店' (->'没定酒店' vs '没订酒店') are 1-char edit-distance typos
        self.assertEqual(rep["jaZh"]["near1CharTypoCount"], 2)
        # In all 3 ja_zh sentences above, the Japanese surrounding context itself is 100% accurate (0.0 CER, 1.0 Recall)
        self.assertEqual(rep["jaZh"]["avgJaContextCER"], 0.0)
        self.assertEqual(rep["jaZh"]["avgJaContextRecall"], 1.0)

    def test_oracle_ground_truth_reference_has_zero_error(self):
        # Feeding exact ground-truth expected sentences MUST yield 0.0 WER/CER and 1.0 Recall across every group!
        full_held_out = SAMPLE_CORPUS + [
            ("ja_zh", "この靴は少し 太小了 と思います。", [("ja", "この靴は少し"), ("zh", "太小了"), ("ja", "と思います")], "太小了"),
            ("ja_zh", "今日は残業で、ちょっと 来不及了。", [("ja", "今日は残業で、ちょっと"), ("zh", "来不及了")], "来不及"),
            ("ja_zh", "カードを忘れたので、扫码支付 できますか？", [("ja", "カードを忘れたので"), ("zh", "扫码支付"), ("ja", "できますか")], "扫码支付"),
        ]
        cases = [evaluate_asr_case(g, exp, pts, zh, exp) for g, exp, pts, zh in full_held_out]
        rep = summarize_asr_corpus(cases)
        self.assertTrue(rep["integrityGatePassed"])
        self.assertEqual(rep["enZh"]["avgEnContextWER"], 0.0)
        self.assertEqual(rep["enZh"]["avgEnContextRecall"], 1.0)
        self.assertEqual(rep["jaZh"]["avgJaContextCER"], 0.0)
        self.assertEqual(rep["jaZh"]["avgJaContextRecall"], 1.0)
        self.assertEqual(rep["pureJa"]["avgCER"], 0.0)

    def test_all_36_phase26_prompts_oracle_zero_error_and_extra_en_penalized(self):
        import sys
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from phase26_human_corpus import DEFAULT_PROMPTS

        self.assertEqual(len(DEFAULT_PROMPTS), 36)
        cases = [
            evaluate_asr_case(p["group"], p["text"], [(a, b) for a, b in p["parts"]], p["zh"], p["text"])
            for p in DEFAULT_PROMPTS
        ]
        for p, c in zip(DEFAULT_PROMPTS, cases):
            self.assertEqual(c["errorTypes"], [], f"Prompt {p['id']} had unexpected oracle error: {c}")
            if p["group"] == "en_zh":
                self.assertEqual(c["enContextWER"], 0.0, f"Prompt {p['id']} enContextWER != 0: {c}")
            elif p["group"] == "ja_zh":
                self.assertEqual(c["jaContextCER"], 0.0, f"Prompt {p['id']} jaContextCER != 0: {c}")
            else:
                self.assertEqual(c["pureJaCER"], 0.0, f"Prompt {p['id']} pureJaCER != 0: {c}")

        rep = summarize_asr_corpus(cases)
        self.assertTrue(rep["integrityGatePassed"])
        self.assertEqual(rep["enZh"]["avgEnContextWER"], 0.0)
        self.assertEqual(rep["jaZh"]["avgJaContextCER"], 0.0)
        self.assertEqual(rep["pureJa"]["avgCER"], 0.0)

        # Extra unannotated English words MUST still be counted as WER insertion errors!
        ez06 = next(p for p in DEFAULT_PROMPTS if p["id"] == "ez_06")
        extra_en = evaluate_asr_case(
            ez06["group"],
            ez06["text"],
            [(a, b) for a, b in ez06["parts"]],
            ez06["zh"],
            "Let's actually go AA制 for dinner tonight so it's simple.",
        )
        self.assertGreater(extra_en["enContextWER"], 0.0)

    def test_phase26_eval_incomplete_recordings_never_returns_ok_true(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import phase26_human_corpus as p26

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Only 1 of 36 WAVs recorded -> evaluate_full_corpus MUST return ok=False!
            (tmp_path / "jz_01.wav").write_bytes(b"RIFF" + b"\x00" * 64)
            manifest = {
                "prompts": p26.DEFAULT_PROMPTS,
                "recordings": {"jz_01": {"wavFile": "jz_01.wav", "durationSec": 1.2}},
            }
            (tmp_path / "manifest.json").write_text(__import__("json").dumps(manifest), encoding="utf-8")
            fake_models = {
                m: {"status": "BENCHMARKED", "count": 1, "cases": []} for m in p26.MODEL_ORDER
            }
            with patch.object(p26, "CORPUS_DIR", tmp_path), patch.object(p26, "MANIFEST_PATH", tmp_path / "manifest.json"), patch.object(p26, "_dispatch_three_models", return_value=(fake_models, [])):
                rep = p26.evaluate_full_corpus()
                self.assertFalse(rep["ok"])
                self.assertFalse(rep["evaluationComplete"])
                self.assertEqual(len(rep["missingPromptIds"]), 35)

            # Even if all 36 WAVs exist, if ANY of the 3 models fails/skips -> ok MUST be False!
            all_recs = {}
            for prm in p26.DEFAULT_PROMPTS:
                fn = f"{prm['id']}.wav"
                (tmp_path / fn).write_bytes(b"RIFF" + b"\x00" * 64)
                all_recs[prm["id"]] = {"wavFile": fn, "durationSec": 1.2}
            (tmp_path / "manifest.json").write_text(__import__("json").dumps({"prompts": p26.DEFAULT_PROMPTS, "recordings": all_recs}), encoding="utf-8")
            skipped_models = {
                "whisper-large-v3-turbo": {"status": "BENCHMARKED", "count": 36},
                "SenseVoice-Small-int8": {"status": "FAILED", "error": "missing weights"},
                "Qwen3-ASR-0.6B-bf16": {"status": "FAILED", "error": "missing weights"},
            }
            with patch.object(p26, "CORPUS_DIR", tmp_path), patch.object(p26, "MANIFEST_PATH", tmp_path / "manifest.json"), patch.object(p26, "_dispatch_three_models", return_value=(skipped_models, ["SenseVoice failed", "Qwen3 failed"])):
                rep2 = p26.evaluate_full_corpus()
                self.assertFalse(rep2["ok"])
                self.assertFalse(rep2["evaluationComplete"])

    def test_hybrid_consensus_rejects_uncorrelated_pure_ja_homophones(self):
        from hybrid_asr_worker import extract_consensus_mandarin

        # Pure JA uncorrelated Chinese homophones across CTC vs Audio-LLM -> None
        self.assertIsNone(extract_consensus_mandarin("毎朝こへ", "可恨", "啊，卖呀！啥？口香"))
        self.assertIsNone(extract_consensus_mandarin("動作", "動作", "那，都是啥"))
        # 1-char random collision on >=4-char loanword transliteration -> None
        self.assertIsNone(extract_consensus_mandarin("一括払い", "卡嘴了", "对，一卡次巴拉伊。"))

    def test_hybrid_consensus_trims_particle_bleed_and_preserves_prefix(self):
        from hybrid_asr import is_hybrid_requested
        from hybrid_asr_worker import extract_consensus_mandarin

        self.assertTrue(is_hybrid_requested("hybrid-phase26"))
        self.assertTrue(is_hybrid_requested(""))
        self.assertFalse(is_hybrid_requested("mlx-community/whisper-large-v3-turbo"))

        # Particle bleed trimmed via kana-aware SenseVoice Han boundary
        self.assertEqual(extract_consensus_mandarin("ァ表", "と发票", "和发票。"), "发票")
        self.assertEqual(extract_consensus_mandarin("茶パン", "加班し", "都加班"), "加班")
        # Discordant boundary tails stripped via >=3-char common Mandarin core
        self.assertEqual(extract_consensus_mandarin("性价比高た", "性价比很高价", "性价比很高的油。"), "性价比很高")
        # Shared Japanese kanji prefix preserved when completing Mandarin suffix
        self.assertEqual(extract_consensus_mandarin("多分不太能", "は多分不太可能", "啊，大本不太可能。"), "多分不太可能")


if __name__ == "__main__":
    unittest.main()
