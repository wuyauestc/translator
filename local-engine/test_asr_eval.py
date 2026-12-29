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

    def test_hybrid_consensus_rejects_polarity_inversions_and_1char_collisions(self):
        from hybrid_asr import is_hybrid_requested
        from hybrid_asr_worker import extract_consensus_mandarin, extract_legacy_consensus_mandarin

        self.assertTrue(is_hybrid_requested("hybrid-phase26"))
        self.assertTrue(is_hybrid_requested(""))
        self.assertFalse(is_hybrid_requested("mlx-community/whisper-large-v3-turbo"))

        # P0-1: All 4 polarity / antonym disagreement cases MUST reject automatic replacement!
        for sv_zh, qwen_zh in [
            ("可以", "不可以"),
            ("不可以", "可以"),
            ("加班", "不加班"),
            ("太贵", "太便宜"),
        ]:
            self.assertIsNone(
                extract_consensus_mandarin("仮", sv_zh, qwen_zh),
                f"Strict consensus must reject semantic inversion ({sv_zh!r} vs {qwen_zh!r})",
            )

        # Reversed common characters and 1-char random overlaps MUST return None
        self.assertIsNone(extract_consensus_mandarin("大きい", "大小", "小心大雨"))
        self.assertIsNone(extract_consensus_mandarin("電車", "电车", "电视"))
        self.assertIsNone(extract_consensus_mandarin("コーヒー", "可乐", "可怕"))
        self.assertIsNone(extract_consensus_mandarin("に行く", "你们", "你好"))
        self.assertIsNone(extract_consensus_mandarin("毎朝こへ", "可恨", "啊，卖呀！啥？口香"))
        self.assertIsNone(extract_consensus_mandarin("動作", "動作", "那，都是啥"))
        self.assertIsNone(extract_consensus_mandarin("一括払い", "卡嘴了", "对，一卡次巴拉伊。"))

        # Full-candidate agreement after 1-to-1 Traditional->Simplified glyph folding succeeds cleanly
        self.assertIsNone(extract_consensus_mandarin("仮", "下午3点", "下午5点"))
        self.assertIsNone(extract_consensus_mandarin("仮", "买A款", "买B款"))
        self.assertIsNone(extract_consensus_mandarin("仮", "每斤2.5元", "每斤25元"))
        self.assertEqual(extract_consensus_mandarin("仮", "下午3點", "下午3点。"), "下午3点")
        self.assertEqual(extract_consensus_mandarin("雑チ", "早起", "早起。"), "早起")
        self.assertEqual(extract_consensus_mandarin("充電", "充電的地方", "充电的地方。"), "充电的地方")

        # Legacy heuristic function kept isolated for A/B/C audit comparison only
        self.assertEqual(extract_legacy_consensus_mandarin("ァ表", "と发票", "和发票。"), "发票")

    def test_p1_1_sensevoice_ctc_tail_preserved_and_mixed_routing(self):
        from types import SimpleNamespace
        import numpy as np
        from hybrid_asr_worker import HybridASREngine

        class FakeSV:
            blank_id = 0
            F = 12

            def __init__(self, ja_seq, zh_seq=()):
                self.tokens = ["", "<|zh|>", "<|emo|>", "<|speech|>", "<|itn|>"]
                self.tokens += sorted(set(w for seq in (ja_seq, zh_seq) for _, w, _ in seq))
                self.seq = [ja_seq, zh_seq, ja_seq]
                self.tokenizer = self

            def extract_feat(self, wav):
                return np.zeros((1, self.F, 560), dtype="f"), np.array([self.F], dtype="i")

            def read_tags(self, lang, mode):
                return [{"ja": 0, "zh": 1, "auto": 2}[lang]], [0]

            def decode(self, ids):
                return "".join(self.tokens[x] for x in ids)

            def infer(self, features, lengths, lids, tnids):
                n = int(lengths[0]) + 4  # 12 input frames + 4 prefix tags = 16 encoded frames
                k = len(self.tokens)
                probs = np.full((n, k), 1e-6)
                probs[:, 0] = 1 - (k - 1) * 1e-6
                for x in range(4):
                    probs[x, 0], probs[x, x + 1] = probs[x, x + 1], probs[x, 0]
                for t, s, p in self.seq[int(lids[0])]:
                    probs[t, :] = (1 - p) / (k - 1)
                    probs[t, self.tokens.index(s)] = p
                return np.log(probs[None, :, :]), np.array([n], dtype="i")

        tail = [(5, "明日", 0.99), (13, "です", 0.99), (15, "か", 0.99)]
        eng = HybridASREngine.__new__(HybridASREngine)
        eng.sv = FakeSV(tail)
        eng.qwen = SimpleNamespace(transcribe=lambda x: SimpleNamespace(text="fallback-en", language="English"))

        out_ja = eng.transcribe(np.zeros(11520, dtype="f"), "ja")
        self.assertEqual(out_ja["text"], "明日ですか")

        out_mixed = eng.transcribe(np.zeros(11520, dtype="f"), "mixed")
        self.assertEqual(out_mixed["text"], "明日ですか")
        self.assertEqual(out_mixed["mixedDetected"], "ja")

    def test_p0_3_hybrid_replaced_and_disputed_spans_never_scorable_ja(self):
        import io
        import sys
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        import soundfile as sf
        import server

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from phase26_human_corpus import DEFAULT_PROMPTS

        buf = io.BytesIO()
        sf.write(buf, np.zeros(4 * 16000, dtype="float32"), 16000, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
        hub = server.ModelHub()

        ja_zh_prompts = [p for p in DEFAULT_PROMPTS if p["group"] == "ja_zh"]
        self.assertEqual(len(ja_zh_prompts), 16)

        with patch.object(server, "is_hybrid_available", return_value=True), patch.object(
            hub.hybrid_asr, "transcribe_16k"
        ) as mock_worker:
            for strip_spaces in (False, True):
                for p in ja_zh_prompts:
                    txt = p["text"].replace(" ", "") if strip_spaces else p["text"]
                    zh = p["zh"]
                    c0 = txt.index(zh)
                    c1 = c0 + len(zh)
                    mock_worker.return_value = {
                        "ok": True,
                        "route": "ja_dual_ctc_qwen_consensus",
                        "text": txt,
                        "replaced": [
                            {
                                "ja": "placeholder",
                                "svZh": zh,
                                "qwenZh": zh,
                                "chosen": zh,
                                "charStart": c0,
                                "charEnd": c1,
                                "approxStartSec": 1.0,
                                "approxEndSec": 1.8,
                                "source": "strict_consensus_zh",
                                "uncertain": False,
                            }
                        ],
                    }
                    res = hub.transcribe_pcm16_or_wav(wav_bytes, "ja", "hybrid-phase26")
                    self.assertTrue(res["hasChineseBridge"], f"{p['id']} strip={strip_spaces} lost hasChineseBridge")
                    bad_scorable = [s for s in res["segments"] if zh in s["text"] and s["scorable"]]
                    self.assertEqual(bad_scorable, [], f"{p['id']} strip={strip_spaces} leaked zh into scorable: {bad_scorable}")
                    normal_ja = [s for s in res["segments"] if s["lang"] == "ja" and s["scorable"]]
                    self.assertGreaterEqual(len(normal_ja), 1, f"{p['id']} strip={strip_spaces} lost all scorable Japanese spans")

            # Disputed code-switch slot -> uncertain=True, scorable=False
            mock_worker.return_value = {
                "ok": True,
                "route": "ja_dual_ctc_qwen_consensus",
                "text": "今日は茶パンしています。",
                "segments": [
                    {"start": 0.0, "end": 0.6, "charStart": 0, "charEnd": 3, "text": "今日は", "lang": "ja", "source": "sensevoice_ja_ctc", "boundaryKind": "ctc_approx_window", "uncertain": False, "scorable": True},
                    {"start": 0.6, "end": 1.4, "charStart": 3, "charEnd": 6, "text": "茶パン", "lang": "uncertain", "source": "disputed_code_switch", "boundaryKind": "ctc_approx_window", "jaCandidate": "茶パン", "zhCandidate": "都加班", "uncertain": True, "scorable": False},
                    {"start": 1.4, "end": 2.2, "charStart": 6, "charEnd": 12, "text": "しています。", "lang": "ja", "source": "sensevoice_ja_ctc", "boundaryKind": "ctc_approx_window", "uncertain": False, "scorable": True},
                ],
            }
            disputed_res = hub.transcribe_pcm16_or_wav(wav_bytes, "ja", "hybrid-phase26")
            disputed_spans = [s for s in disputed_res["segments"] if s["text"] == "茶パン"]
            self.assertEqual(len(disputed_spans), 1)
            self.assertTrue(disputed_spans[0]["uncertain"])
            self.assertFalse(disputed_spans[0]["scorable"])

    def test_p1_2_polarity_inversion_detected_in_asr_eval(self):
        import sys
        from pathlib import Path

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from phase26_human_corpus import DEFAULT_PROMPTS

        mixed_prompts = [p for p in DEFAULT_PROMPTS if p["group"] in ("ja_zh", "en_zh")]
        self.assertEqual(len(mixed_prompts), 28)
        inverted_cases = [
            evaluate_asr_case(p["group"], p["text"], [(a, b) for a, b in p["parts"]], p["zh"], p["text"].replace(p["zh"], "不" + p["zh"], 1))
            for p in mixed_prompts
        ]
        rep = summarize_asr_corpus(inverted_cases)
        total_inv = rep["jaZh"]["polarityInvertedCount"] + rep["enZh"]["polarityInvertedCount"]
        total_exact = rep["jaZh"]["exactSpanHits"] + rep["enZh"]["exactSpanHits"]
        self.assertEqual(total_inv, 28)
        self.assertEqual(total_exact, 0)
        self.assertFalse(rep["integrityGatePassed"])

    def test_p1_4_incomplete_weights_and_stderr_flood_fallback_cleanly(self):
        import asyncio
        import base64
        import io
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        import soundfile as sf
        import hybrid_asr as ha
        import server

        fake_whisper = types.ModuleType("mlx_whisper")
        w_calls = []

        def stub_transcribe(audio, path_or_hf_repo, **kwargs):
            w_calls.append(path_or_hf_repo)
            return {"text": "Local Whisper fallback ok.", "language": "en"}

        fake_whisper.transcribe = stub_transcribe

        wav_buf = io.BytesIO()
        sf.write(wav_buf, np.zeros(8000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
        req = server.ASRRequest(audioBase64=base64.b64encode(wav_buf.getvalue()).decode(), whisperModel="hybrid-phase26")

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"mlx_whisper": fake_whisper}):
            folder = Path(tmp)
            sv_dir = folder / "sv"
            qw_dir = folder / "qw"
            sv_dir.mkdir()
            qw_dir.mkdir()
            for fn in ("model_quant.onnx", "config.yaml", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"):
                (sv_dir / fn).write_bytes(b"ok")
            # Only config.json, NO .safetensors -> MUST report unavailable!
            (qw_dir / "config.json").write_text("{}", encoding="utf-8")

            worker_py = folder / "stub_worker.py"
            worker_py.write_text('print(\'{"ok": false, "ready": false, "error": "load failed"}\', flush=True)\n', encoding="utf-8")

            with patch.object(ha, "PHASE26_PYTHON", Path(sys.executable)), patch.object(
                ha, "WORKER_SCRIPT", worker_py
            ), patch.object(ha, "SENSEVOICE_DIR", sv_dir), patch.object(ha, "QWEN3_ASR_DIR", qw_dir):
                self.assertFalse(ha.is_hybrid_available())
                r1 = asyncio.run(server.api_asr(req))
                self.assertTrue(r1["asrBackend"].startswith("whisper-fallback:"))
                self.assertIn("safetensors", r1["asrFallbackReason"])

                # Now add dummy .safetensors + flood 1 MiB to stderr -> MUST NOT deadlock gpu_lock!
                (qw_dir / "model.safetensors").write_bytes(b"weights")
                self.assertTrue(ha.is_hybrid_available())
                worker_py.write_text(
                    'import sys\n'
                    'print(\'{"ok": true, "ready": true}\', flush=True)\n'
                    'sys.stdin.readline()\n'
                    'sys.stderr.buffer.write(b"E" * (1024 * 1024))\n'
                    'sys.stderr.flush()\n'
                    'print(\'{"ok": true, "text": "No hang.", "route": "stub", "detectedLang": "en"}\', flush=True)\n',
                    encoding="utf-8",
                )
                import os as _os
                saved_fd2 = _os.dup(2)
                devnull_fd = _os.open(_os.devnull, _os.O_WRONLY)
                try:
                    _os.dup2(devnull_fd, 2)
                    r2 = asyncio.run(server.api_asr(req))
                finally:
                    _os.dup2(saved_fd2, 2)
                    _os.close(devnull_fd)
                    _os.close(saved_fd2)
                self.assertEqual(r2["verbatimTranscript"], "No hang.")
                self.assertFalse(server.hub.gpu_lock.locked())
                server.hub.hybrid_asr.shutdown()

    def test_pure_en_all_wrong_chinese_and_blind20_multispan_synthetic_checks(self):
        import io
        import json
        import sys
        import tempfile
        from pathlib import Path
        import numpy as np
        import soundfile as sf

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import eval_blind20 as b20

        # 1. Pure English transcribed as completely unrelated Chinese MUST report high WER, FP flag, and fail gate!
        c_en_bad = evaluate_asr_case("pure_en", "Can I have the blue one?", [("en", "Can I have the blue one?")], "", "想要红的")
        self.assertIsNotNone(c_en_bad["pureEnWER"])
        self.assertGreaterEqual(c_en_bad["pureEnWER"], 1.0)
        self.assertTrue(c_en_bad["pureEnZhFalsePositive"])
        self.assertIn("high_en_wer", c_en_bad["errorTypes"])
        self.assertIn("false_positive_zh_flag", c_en_bad["errorTypes"])
        self.assertFalse(summarize_asr_corpus([c_en_bad])["integrityGatePassed"])

        # 2. Multi-span bracketed reference parsing & separate per-span accounting + missing-item refusal
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "blind20"
            bdir.mkdir()
            wav_buf = io.BytesIO()
            sf.write(wav_buf, np.ones(8000, dtype=np.float32) * 0.05, 16000, format="WAV", subtype="PCM_16")
            wav_bytes = wav_buf.getvalue()

            # Missing WAVs / blank references MUST return ok=False
            (bdir / "references.tsv").write_text("id\tgroup\tlang\tspoken_with_zh_in_brackets\tmeaning\nb01\tja_zh\tja\t\t\n", encoding="utf-8")
            inc = b20.evaluate_blind20_corpus(bdir, transcribe_fn=lambda wb, lg: {"verbatimTranscript": "x"})
            self.assertFalse(inc["ok"])
            self.assertEqual(len(inc["missingWavs"]), 20)

            # Full 20 synthetic items: b08 has TWO Chinese spans (1 primary retained, 1 candidate-only),
            # b04 has a wrong auto-replacement ("下午5点" vs "[下午3点]"), b20 pure_en outputs wrong Chinese "想要红的"
            tsv_rows = ["id\tgroup\tlang\tspoken_with_zh_in_brackets\tmeaning"]
            recs = {}
            fake_outputs = {}
            for i in range(1, 21):
                pid = f"b{i:02d}"
                (bdir / f"{pid}.wav").write_bytes(wav_bytes)
                recs[pid] = {"wavFile": f"{pid}.wav", "durationSec": 0.5}
                if i == 4:
                    grp, lg = "ja_zh", "ja"
                    ref_s = "日曜日の [下午3点] に予約したいです。"
                    fake_outputs[pid] = {
                        "verbatimTranscript": "日曜日の下午5点に予約したいです。",
                        "replacedSpans": [{"ja": "午後", "svZh": "下午5点", "qwenZh": "下午5点", "chosen": "下午5点"}],
                        "segments": [],
                    }
                elif i == 8:
                    grp, lg = "ja_zh", "ja"
                    ref_s = "急用で [临时有事] になったので、[改天] にしましょう。"
                    fake_outputs[pid] = {
                        "verbatimTranscript": "急用で临时有事になったので、カイテンにしましょう。",
                        "replacedSpans": [{"ja": "リンジ", "svZh": "临时有事", "qwenZh": "临时有事", "chosen": "临时有事"}],
                        "segments": [
                            {"text": "カイテン", "lang": "uncertain", "zhCandidate": "改天", "uncertain": True, "scorable": False}
                        ],
                    }
                elif i <= 8:
                    grp, lg = "ja_zh", "ja"
                    ref_s = "このサイズを [换一下] お願いします。"
                    fake_outputs[pid] = {
                        "verbatimTranscript": "このサイズを换一下お願いします。",
                        "replacedSpans": [{"ja": "フアン", "chosen": "换一下"}],
                        "segments": [],
                    }
                elif i <= 14:
                    grp, lg = "pure_ja", "ja"
                    ref_s = "日曜日は駅の前で会いましょう。"
                    fake_outputs[pid] = {"verbatimTranscript": "日曜日は駅の前で会いましょう。", "segments": []}
                elif i <= 18:
                    grp, lg = "en_zh", "en"
                    ref_s = "We cannot delay this [报销] until next week."
                    fake_outputs[pid] = {"verbatimTranscript": "We cannot delay this 报销 until next week.", "segments": []}
                elif i == 19:
                    grp, lg = "pure_en", "en"
                    ref_s = "I go hiking every Saturday morning."
                    fake_outputs[pid] = {"verbatimTranscript": "I go hiking every Saturday morning.", "segments": []}
                else:
                    grp, lg = "pure_en", "en"
                    ref_s = "Can I have the blue one?"
                    fake_outputs[pid] = {"verbatimTranscript": "想要红的", "segments": []}
                tsv_rows.append(f"{pid}\t{grp}\t{lg}\t{ref_s}\ttest meaning {pid}")

            (bdir / "references.tsv").write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")
            (bdir / "manifest.json").write_text(json.dumps({"recordings": recs}), encoding="utf-8")

            calls = []
            def stub_asr(wb, lg):
                pid = f"b{len(calls) + 1:02d}"
                calls.append((pid, lg))
                return fake_outputs[pid]

            rep = b20.evaluate_blind20_corpus(bdir, transcribe_fn=stub_asr)
            self.assertTrue(rep["ok"], f"Expected complete 20-item evaluation: {rep['errors']}")
            # Verify explicit ja/en routing (14 ja + 6 en)
            self.assertEqual([lg for _, lg in calls], ["ja"] * 14 + ["en"] * 6)
            # b01..b08 have 9 total annotated Chinese spans (b08 has 2 separate spans!):
            # 6 items primary + b08 span#1 primary = 7 primary; b08 span#2 = 1 candidate_only; b04 wrong replacement = 1 missed + 1 wrongReplacement
            jz_sum = rep["groups"]["ja_zh"]
            self.assertEqual(jz_sum["totalAnnotatedZhSpans"], 9)
            self.assertEqual(jz_sum["primaryRetainedCount"], 7)
            self.assertEqual(jz_sum["candidateOnlyCount"], 1)
            self.assertEqual(jz_sum["missedCount"], 1)
            self.assertEqual(jz_sum["wrongReplacementCount"], 1)
            # b20 pure_en all-wrong Chinese is clearly visible (WER >= 0.5 avg across 2 items, 1/2 zhFalsePositives)
            pe_sum = rep["groups"]["pure_en"]
            self.assertGreaterEqual(pe_sum["avgPureEnWER"], 0.5)
            self.assertEqual(pe_sum["zhFalsePositiveCount"], 1)
            self.assertIn("NOT_TESTED", rep["mentorReplyEvaluation"])


if __name__ == "__main__":
    unittest.main()
