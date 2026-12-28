"""
EchoTalk Phase 2.5 Automated Unit Tests for Local Engine Utilities:
1. True tokenizer-measured 4096-token budget enforcement (never relies on message count!).
2. Clause-level EN+ZH, JA+ZH, and pure JA control classification (no false positives on 図書館 / 東京大学!).
3. Language-aware DynamicSentenceBuffer splitting.
"""

from __future__ import annotations

import unittest

from server import (
    DynamicSentenceBuffer,
    MAX_CONTEXT_TOKENS,
    has_chinese_bridge,
    split_and_classify_utterance,
    trim_messages_to_token_budget,
)


class FakeWordTokenizer:
    """Deterministic word/char tokenizer simulating Qwen3 chat template token counting."""

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [i for i, _ in enumerate(text.split())] if " " in text else list(range(len(text)))

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"w{i}" for i in ids)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        toks = []
        for m in messages:
            toks.extend([1, 2, 3])  # role overhead
            toks.extend(self.encode(m.get("content", "")))
        if add_generation_prompt:
            toks.extend([4, 5])
        return toks if tokenize else " ".join(str(x) for x in toks)


class ServerUtilsTest(unittest.TestCase):
    def test_true_4096_token_budget_trims_long_messages_even_under_8_turns(self):
        tok = FakeWordTokenizer()
        sys_prompt = " ".join(["sys"] * 200)
        # Only 6 messages, which old `conv_history[-8:]` would NEVER trim, totaling > 6000 tokens!
        history = [
            {"role": "user", "content": " ".join([f"u{i}" for i in range(1100)])}
            if i % 2 == 0
            else {"role": "assistant", "content": " ".join([f"a{i}" for i in range(1100)])}
            for i in range(6)
        ]
        budgeted, total_tokens = trim_messages_to_token_budget(
            tok,
            sys_prompt,
            history,
            max_context_tokens=MAX_CONTEXT_TOKENS,
            reserve_gen_tokens=260,
        )
        self.assertLessEqual(total_tokens, MAX_CONTEXT_TOKENS - 260)
        self.assertGreaterEqual(len(budgeted), 2)
        # Must preserve the most recent message
        self.assertEqual(budgeted[-1]["content"], history[-1]["content"])

    def test_mixed_ja_zh_detects_chinese_bridge_inside_kana_sentence(self):
        # ChatGPT's exact counterexample that previously failed!
        spans = split_and_classify_utterance("昨日、那个拉面店に行って、很好吃だった。", 3.2, "ja")
        langs = {sp["lang"] for sp in spans}
        self.assertIn("zh", langs, f"Expected Chinese bridge span inside JA+ZH sentence, got {spans}")
        self.assertIn("ja", langs, f"Expected Japanese span inside JA+ZH sentence, got {spans}")
        self.assertTrue(has_chinese_bridge("昨日、那个拉面店に行って、很好吃だった。", "ja"))

    def test_independent_ja_zh_benchmark_clauses(self):
        cases = [
            "明日、我要去银行办手续。",
            "この料理、ちょっと 太咸了。",
            "駅まで 怎么走 ですか？",
            "昨日の会議、真的很累 だった。",
        ]
        for text in cases:
            spans = split_and_classify_utterance(text, 3.0, "ja")
            has_zh = any(sp["lang"] in ("zh", "mixed") for sp in spans)
            self.assertTrue(has_zh, f"Failed to detect Chinese bridge in: {text} -> {spans}")

    def test_pure_japanese_controls_must_not_false_positive_as_chinese(self):
        controls = [
            "図書館。",
            "東京大学。",
            "今日は銀行で手続きをしました。",
            # Phase 2.5.1 Kango regression controls (非常 / 一定 / 不要 are standard Japanese Kango!)
            "非常に便利です。",
            "一定の距離を保ってください。",
            "不要な書類を捨てた。",
            # Phase 2.5.2 '-的' & numeric Kango controls
            "東京駅が目的地です。",
            "質問が一点あります。",
            "社会的責任を果たす。",
        ]
        for text in controls:
            spans = split_and_classify_utterance(text, 2.0, "ja")
            zh_spans = [sp for sp in spans if sp["lang"] in ("zh", "mixed")]
            self.assertEqual(zh_spans, [], f"Pure Japanese control falsely flagged as ZH: {text} -> {spans}")
            self.assertFalse(has_chinese_bridge(text, "ja"), f"has_chinese_bridge false positive on: {text}")

    def test_reflection_1800_max_tokens_strictly_obeys_4096_total_cap_and_keeps_tail(self):
        class WordIdentityTokenizer(FakeWordTokenizer):
            def encode(self, text: str) -> list[str]:  # type: ignore[override]
                return text.split()

            def decode(self, ids: list[str]) -> str:  # type: ignore[override]
                return " ".join(str(x) for x in ids)

        tok = WordIdentityTokenizer()
        sys_prompt = "You are EchoTalk Wise Language Mentor."
        # Huge single reflection prompt with HEADER at top, old turns in middle, and RECENT_TURN + JSON_SCHEMA at end!
        huge_prompt = (
            "HEADER_SCENARIO "
            + " ".join(f"old_{i}" for i in range(4500))
            + " RECENT_TURN_LATEST STRICT_JSON_SCHEMA_END"
        )
        effective_max_gen = min(1800, MAX_CONTEXT_TOKENS // 2)
        budgeted, prompt_toks = trim_messages_to_token_budget(
            tok,
            sys_prompt,
            [{"role": "user", "content": huge_prompt}],
            max_context_tokens=MAX_CONTEXT_TOKENS,
            reserve_gen_tokens=effective_max_gen,
        )
        # Strict invariant: prompt + allowed generation <= 4096!
        self.assertLessEqual(prompt_toks + effective_max_gen, MAX_CONTEXT_TOKENS)
        kept_user = budgeted[-1]["content"]
        self.assertIn("HEADER_SCENARIO", kept_user)
        self.assertIn("RECENT_TURN_LATEST", kept_user)
        self.assertIn("STRICT_JSON_SCHEMA_END", kept_user)

    def test_ambiguous_shared_kanji_in_ja_mode_marked_uncertain_not_scorable(self):
        spans = split_and_classify_utterance("明日", 0.5, "ja")
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["lang"], "uncertain")
        self.assertTrue(spans[0]["uncertain"])
        self.assertFalse(spans[0]["scorable"])

    def test_en_zh_mixed_splits_target_en_and_zh_bridge(self):
        spans = split_and_classify_utterance("I forgot to bring my 充电宝.", 2.4, "en")
        langs = [sp["lang"] for sp in spans]
        self.assertIn("en", langs)
        self.assertIn("zh", langs)
        self.assertTrue(has_chinese_bridge("I forgot to bring my 充电宝.", "en"))
        # Chinese bridge span must NOT be scorable for English pronunciation!
        for sp in spans:
            if sp["lang"] == "zh":
                self.assertFalse(sp["scorable"])

    def test_dynamic_sentence_buffer_respects_ja_fillers_and_en_abbrevs(self):
        jb = DynamicSentenceBuffer("ja")
        self.assertEqual(jb.push("そうですね、"), [])
        self.assertEqual(jb.push("昨日のことなんですが、"), ["そうですね、昨日のことなんですが、"])

        eb = DynamicSentenceBuffer("en")
        self.assertEqual(eb.push("Hello Mr. "), [])
        self.assertEqual(eb.push("Smith, welcome! "), ["Hello Mr. Smith, welcome!"])

    def test_tts_nfkc_and_context_routing(self):
        from tts_engine import resolve_tts_lang

        # Half-width katakana MUST normalize via NFKC and route to Japanese (never English Kokoro!)
        clean_hw, lang_hw = resolve_tts_lang("ﾊｼ", "en")
        self.assertEqual(clean_hw, "ハシ")
        self.assertEqual(lang_hw, "ja")

        # Shared Kanji without Kana respects context target_lang
        self.assertEqual(resolve_tts_lang("東京駅", "ja")[1], "ja")
        self.assertEqual(resolve_tts_lang("東京駅", "mixed")[1], "zh")
        self.assertEqual(resolve_tts_lang("Hello world!", "mixed")[1], "en")


if __name__ == "__main__":
    unittest.main()
