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


if __name__ == "__main__":
    unittest.main()
