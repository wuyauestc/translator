"""
EchoTalk Reference-Based Code-Switching ASR Evaluation Metrics (Phase 2.5.3 / Phase 2.6 Pre-requisite)

Separates raw ASR output from evaluation scoring:
  1. Non-empty transcript rate & unique-output diversity (detects empty / constant-string collapse)
  2. English surrounding-context WER & recall (detects English context deletion)
  3. Japanese surrounding-context CER & LCS recall (detects Japanese context deletion)
  4. Pure-Japanese control full-sentence CER + independent Chinese-intrusion rate (no circular sole-judge heuristic)
  5. Three distinct Chinese bridge retention tiers (never conflating glyph script, homophone typos, and exact hits):
       - Tier 1: Verbatim Simplified match (`很难学` in raw transcript)
       - Tier 2: 1-to-1 Traditional->Simplified glyph normalization (`很難學` -> `很难学`)
       - Tier 3: Near 1-char homophone/typo on >=3-char target (`沒定酒店` -> `没定酒店` vs `没订酒店`, dist=1)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from server import has_chinese_bridge

RE_PUNCT_SPACE = re.compile(r"[\s。、，,．.！？!?「」『』（）()・…\-\~〜'\"“”‘’]+")
RE_EN_WORDS = re.compile(r"[a-z0-9']+")
RE_HAN_CHARS = re.compile(r"[\u4E00-\u9FFF]+")
NEGATION_CHARS = set("不没無无非别未莫勿")

# Standard 1-to-1 Traditional -> Simplified Chinese glyph mapping for evaluation ONLY (never mutates user transcript!)
_TRAD_TO_SIMP_SPECS = """
難:难 學:学 沒:没 訂:订 買:买 賣:卖 銀:银 辦:办 續:续 價:价 錢:钱 電:电 車:车 圖:图 書:书 館:馆
網:网 絡:络 腦:脑 碼:码 鐘:钟 塊:块 張:张 兩:两 誰:谁 兒:儿 頭:头 臉:脸 氣:气 歲:岁 歷:历 節:节
慶:庆 樂:乐 簡:简 單:单 複:复 雜:杂 經:经 驗:验 報:报 紙:纸 筆:笔 視:视 頻:频 導:导 師:师 業:业
務:务 專:专 現:现 實:实 際:际 總:总 結:结 構:构 計:计 劃:划 備:备 記:记 錄:录 測:测 評:评 標:标
確:确 應:应 該:该 選:选 擇:择 決:决 變:变 換:换 轉:转 發:发 達:达 運:运 動:动 產:产 資:资 費:费
購:购 門:门 開:开 關:关 間:间 廳:厅 鐵:铁 飛:飞 場:场 機:机 號:号 體:体 聲:声 畫:画 響:响 會:会
裏:里 裡:里 掃:扫 壞:坏 薦:荐 證:证 簽:签 約:约 預:预 剛:刚 還:还 讓:让 給:给 對:对 時:时 進:进
過:过 種:种 樣:样 飯:饭 幫:帮 貴:贵 熱:热 邊:边 遠:远 長:长 聽:听 見:见 問:问 題:题 習:习 練:练
試:试 語:语 漢:汉 覺:觉 認:认 識:识 請:请 謝:谢 歡:欢 愛:爱 鹹:咸 麵:面 點:点 東:东 國:国 處:处
禮:礼 醫:医 藥:药 護:护 樓:楼 層:层 雙:双 隻:只 條:条 個:个 們:们 說:说 話:话 麼:么 為:为 這:这
後:后 優:优 壓:压 勞:劳 勝:胜 區:区 協:协 卻:却 參:参 員:员 啟:启 團:团 園:园 圍:围 圓:圆 夢:梦
夠:够 夥:伙 奧:奥 獎:奖 婦:妇 媽:妈 寶:宝 寵:宠 審:审 寫:写 寬:宽 寢:寝 尋:寻 將:将 爾:尔 崗:岗
島:岛 嶺:岭 幣:币 幹:干 幾:几 庫:库 廟:庙 廠:厂 廢:废 廣:广 異:异 棄:弃 彌:弥 彎:弯 彈:弹 強:强
歸:归 當:当 徹:彻
"""
TRAD_TO_SIMP_TABLE = str.maketrans(
    dict(item.split(":") for item in _TRAD_TO_SIMP_SPECS.split() if ":" in item)
)


def normalize_quotes(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    for ch in ("’", "‘", "ʼ", "＇", "`"):
        s = s.replace(ch, "'")
    return s


def normalize_trad_glyphs(s: str) -> str:
    return normalize_quotes(s).translate(TRAD_TO_SIMP_TABLE)


def strip_punct(s: str) -> str:
    return RE_PUNCT_SPACE.sub("", normalize_quotes(s))


def katakana_to_hiragana(s: str) -> str:
    out = []
    for ch in s:
        cp = ord(ch)
        if 0x30A1 <= cp <= 0x30F6:
            out.append(chr(cp - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def edit_distance_seq(a: list[Any] | str, b: list[Any] | str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[n]


def lcs_length(a: list[Any] | str, b: list[Any] | str) -> int:
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    return dp[n]


def _excise_matched_zh_spans_for_en(raw_text: str, parts: list[tuple[str, str]], zh_target: str) -> str:
    """
    Deduct at most one matched occurrence per annotated non-English span (e.g. 'AA制', '5G网络')
    before tokenizing English context words, without hardcoding any special vocabulary and while
    still counting any extra unannotated English words as WER insertion errors.
    """
    s = normalize_quotes(raw_text)
    zh_spans = [normalize_quotes(txt).strip() for lg, txt in parts if lg != "en" and txt and txt.strip()]
    if not zh_spans and zh_target and zh_target.strip():
        zh_spans = [normalize_quotes(zh_target).strip()]
    for sp in zh_spans:
        s_fold = s.translate(TRAD_TO_SIMP_TABLE).lower()
        sp_fold = sp.translate(TRAD_TO_SIMP_TABLE).lower()
        if not sp_fold:
            continue
        idx = s_fold.find(sp_fold)
        if idx != -1:
            s = s[:idx] + " " + s[idx + len(sp_fold) :]
    return s


def extract_en_words(s: str) -> list[str]:
    cleaned = normalize_quotes(s).lower()
    return [w.strip("'") for w in RE_EN_WORDS.findall(cleaned) if w.strip("'")]


def classify_zh_target_match(zh_target: str, raw_transcript: str) -> tuple[str, int | None]:
    """
    Classify how (or whether) `zh_target` was retained in `raw_transcript` WITHOUT mutating raw_transcript:
      - 'exact_simplified': exact Simplified target substring present
      - 'trad_glyph_normalized': 1-to-1 Traditional->Simplified glyph mapping recovers exact target (e.g. 很難學 -> 很难学)
      - 'near_1char_typo': min sliding-window edit distance == 1 on target len >= 3 (e.g. 沒定酒店 -> 没定酒店 vs 没订酒店)
      - 'missed_or_assimilated': absent or assimilated into foreign phonetics (e.g. 西手間, 掃ま支付)
    """
    target = strip_punct(zh_target)
    raw_clean = strip_punct(raw_transcript)
    if not target:
        return "not_applicable", None
    if not raw_clean:
        return "empty_transcript", len(target)
    if target in raw_clean:
        return "exact_simplified", 0
    norm_clean = strip_punct(normalize_trad_glyphs(raw_transcript))
    if target in norm_clean:
        return "trad_glyph_normalized", 0
    k = len(target)
    if k >= 3 and len(norm_clean) >= k:
        best = min(edit_distance_seq(target, norm_clean[i : i + k]) for i in range(len(norm_clean) - k + 1))
        if best == 1:
            return "near_1char_typo", 1
        return "missed_or_assimilated", best
    return "missed_or_assimilated", edit_distance_seq(target, norm_clean)


def _score_ja_context_and_extract_slot(parts: list[tuple[str, str]], raw_transcript: str) -> tuple[float | None, float | None, str]:
    """
    Bounded-slot DP measuring Japanese context CER & Recall while ALSO backtracing the exact
    realized substring absorbed by the Chinese slot(s), so extra/negated modifiers inside the slot
    (e.g. '不加班' vs '加班', '你换一下的' vs '换一下') are detected explicitly!
    """
    tokens: list[tuple[str, Any]] = []
    total_ja = 0
    for lg, txt in parts:
        cleaned = katakana_to_hiragana(strip_punct(txt))
        if not cleaned:
            continue
        if lg == "ja":
            for ch in cleaned:
                tokens.append(("ja", ch))
                total_ja += 1
        else:
            max_absorb = max(len(cleaned) * 2, len(cleaned) + 3)
            tokens.append(("slot", max_absorb))

    if total_ja == 0:
        return None, None, ""

    raw_stripped = strip_punct(raw_transcript)
    hyp = katakana_to_hiragana(raw_stripped)
    m, n = len(tokens), len(hyp)

    INF = 10**9
    dp = [[INF] * (n + 1) for _ in range(m + 1)]
    parent: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0
    for j in range(1, n + 1):
        dp[0][j] = j
        parent[0][j] = (0, j - 1)

    mdp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        kind, val = tokens[i - 1]
        if kind == "ja":
            dp[i][0] = dp[i - 1][0] + 1
            parent[i][0] = (i - 1, 0)
            mdp[i][0] = mdp[i - 1][0]
            for j in range(1, n + 1):
                cost = 0 if hyp[j - 1] == val else 1
                c_sub = dp[i - 1][j - 1] + cost
                c_del = dp[i - 1][j] + 1
                c_ins = dp[i][j - 1] + 1
                if c_sub <= c_del and c_sub <= c_ins:
                    dp[i][j] = c_sub
                    parent[i][j] = (i - 1, j - 1)
                elif c_del <= c_ins:
                    dp[i][j] = c_del
                    parent[i][j] = (i - 1, j)
                else:
                    dp[i][j] = c_ins
                    parent[i][j] = (i, j - 1)

                mdp[i][j] = max(
                    mdp[i - 1][j],
                    mdp[i][j - 1],
                    mdp[i - 1][j - 1] + (1 if cost == 0 else 0),
                )
        else:
            max_abs = int(val)
            for j in range(n + 1):
                lo = max(0, j - max_abs)
                best_edit = INF
                best_p: tuple[int, int] = (i - 1, j)
                for k in range(0, j - lo + 1):
                    cand = dp[i - 1][j - k]
                    if cand < best_edit:
                        best_edit = cand
                        best_p = (i - 1, j - k)
                if j > 0 and dp[i][j - 1] + 1 < best_edit:
                    best_edit = dp[i][j - 1] + 1
                    best_p = (i, j - 1)
                dp[i][j] = best_edit
                parent[i][j] = best_p

                best_match = max(mdp[i - 1][j - k] for k in range(0, j - lo + 1))
                if j > 0:
                    best_match = max(best_match, mdp[i][j - 1])
                mdp[i][j] = best_match

    # Backtrace realized characters absorbed by ("slot", ...) states
    slot_End_by_i: dict[int, int] = {}
    slot_Start_by_i: dict[int, int] = {}
    ci, cj = m, n
    while ci > 0 or cj > 0:
        p = parent[ci][cj]
        if p is None:
            break
        pi, pj = p
        if ci > 0 and tokens[ci - 1][0] == "slot":
            if ci not in slot_End_by_i:
                slot_End_by_i[ci] = cj
            if pi == ci - 1:
                slot_Start_by_i[ci] = pj
        ci, cj = pi, pj

    slot_pieces = []
    for idx_tok in sorted(slot_Start_by_i.keys()):
        s0 = slot_Start_by_i[idx_tok]
        e0 = slot_End_by_i.get(idx_tok, s0)
        if e0 > s0:
            slot_pieces.append(raw_stripped[s0:e0])

    cer = round(dp[m][n] / total_ja, 3)
    recall = round(mdp[m][n] / total_ja, 3)
    return cer, recall, "".join(slot_pieces)


def score_ja_context_with_slots(parts: list[tuple[str, str]], raw_transcript: str) -> tuple[float | None, float | None]:
    cer, recall, _ = _score_ja_context_and_extract_slot(parts, raw_transcript)
    return cer, recall


def classify_zh_span_semantics(
    group: str,
    zh_target: str,
    raw_transcript: str,
    zh_tier: str,
    realized_ja_slot: str = "",
) -> dict[str, Any]:
    """
    Distinguish keyword substring appearance (`zhMatchTier`) from complete Chinese span fidelity:
      - 'exact_span': complete target Chinese phrase matched with ZERO extra/negating Chinese characters
      - 'polarity_inverted': target keyword present, but extra unannotated negation ('不/没/无/非/别/未/勿') attached!
      - 'extra_zh_chars': target keyword present, but extra unannotated Chinese characters attached (e.g. '你换一下的', '都加班')
      - 'omitted_or_substituted': target Chinese phrase missing, partial, or assimilated
      - 'not_applicable': pure target-language control item
    """
    target_clean = strip_punct(zh_target)
    if not target_clean or group in ("pure_ja", "pure_en"):
        return {
            "status": "not_applicable",
            "realizedSpan": None,
            "extraZhChars": "",
            "polarityInverted": False,
            "needsManualReview": False,
        }

    target_fold = normalize_trad_glyphs(target_clean)
    if zh_tier not in ("exact_simplified", "trad_glyph_normalized"):
        has_sub_evidence = bool(realized_ja_slot) or bool(RE_HAN_CHARS.search(raw_transcript))
        return {
            "status": "omitted_or_substituted",
            "realizedSpan": realized_ja_slot or None,
            "extraZhChars": "",
            "polarityInverted": False,
            "needsManualReview": (zh_tier == "near_1char_typo") or has_sub_evidence,
        }

    if group == "en_zh":
        # In EN+ZH, compare all Han characters in raw_transcript against Han characters in zh_target
        target_han = "".join(RE_HAN_CHARS.findall(target_fold))
        actual_han_raw = "".join(RE_HAN_CHARS.findall(raw_transcript))
        actual_han_fold = normalize_trad_glyphs(actual_han_raw)
        realized = actual_han_raw or strip_punct(raw_transcript)
        extra = actual_han_fold.replace(target_han, "", 1) if target_han in actual_han_fold else actual_han_fold
    else:
        # In JA+ZH, inspect the DP-aligned realized slot between Japanese prefix and suffix
        realized = realized_ja_slot
        slot_fold = normalize_trad_glyphs(realized)
        if target_fold and target_fold in slot_fold:
            extra_raw = slot_fold.replace(target_fold, "", 1)
            extra = "".join(RE_HAN_CHARS.findall(extra_raw))
        else:
            # Fallback check: check immediately preceding character before target in raw transcript for negation
            norm_full = strip_punct(normalize_trad_glyphs(raw_transcript))
            pos = norm_full.find(target_fold)
            prev_ch = norm_full[pos - 1] if pos > 0 else ""
            extra = prev_ch if prev_ch in NEGATION_CHARS else ""

    if not extra:
        return {
            "status": "exact_span",
            "realizedSpan": realized or target_clean,
            "extraZhChars": "",
            "polarityInverted": False,
            "needsManualReview": False,
        }

    if any(ch in NEGATION_CHARS for ch in extra):
        return {
            "status": "polarity_inverted",
            "realizedSpan": realized,
            "extraZhChars": extra,
            "polarityInverted": True,
            "needsManualReview": True,
        }

    return {
        "status": "extra_zh_chars",
        "realizedSpan": realized,
        "extraZhChars": extra,
        "polarityInverted": False,
        "needsManualReview": True,
    }


def evaluate_asr_case(
    group: str,
    expected: str,
    parts: list[tuple[str, str]],
    zh_target: str,
    raw_transcript: str,
) -> dict[str, Any]:
    """Evaluate a single utterance across context fidelity, WER/CER, and tiered Chinese retention."""
    raw = (raw_transcript or "").strip()
    clean_hyp = strip_punct(raw)
    non_empty = len(clean_hyp) > 0
    errors: list[str] = []
    if not non_empty:
        errors.append("empty_output")

    zh_tier, zh_dist = classify_zh_target_match(zh_target, raw)

    en_wer: float | None = None
    en_recall: float | None = None
    ja_cer: float | None = None
    ja_recall: float | None = None
    realized_ja_slot = ""
    pure_ja_cer: float | None = None
    pure_ja_zh_fp = False
    pure_en_wer: float | None = None
    pure_en_recall: float | None = None
    pure_en_zh_fp = False

    if group == "en_zh":
        ref_en_words = extract_en_words(" ".join(txt for lg, txt in parts if lg == "en"))
        hyp_en_words = extract_en_words(_excise_matched_zh_spans_for_en(raw, parts, zh_target))
        if ref_en_words:
            dist = edit_distance_seq(ref_en_words, hyp_en_words)
            en_wer = round(dist / len(ref_en_words), 3)
            en_recall = round(lcs_length(ref_en_words, hyp_en_words) / len(ref_en_words), 3)
            if en_recall < 0.6:
                errors.append("en_context_lost")
        if zh_tier not in ("exact_simplified", "trad_glyph_normalized"):
            errors.append(f"zh_{zh_tier}")

    elif group == "ja_zh":
        ja_cer, ja_recall, realized_ja_slot = _score_ja_context_and_extract_slot(parts, raw)
        if ja_recall is not None and ja_recall < 0.6:
            errors.append("ja_context_lost")
        if zh_tier not in ("exact_simplified", "trad_glyph_normalized"):
            errors.append(f"zh_{zh_tier}")

    elif group == "pure_ja":
        ref_full = katakana_to_hiragana(strip_punct(expected))
        hyp_full = katakana_to_hiragana(clean_hyp)
        if ref_full:
            pure_ja_cer = round(edit_distance_seq(ref_full, hyp_full) / len(ref_full), 3)
            if pure_ja_cer > 0.40:
                errors.append("high_ja_cer")
        pure_ja_zh_fp = bool(has_chinese_bridge(raw, "ja"))
        if pure_ja_zh_fp:
            errors.append("false_positive_zh_flag")

    elif group == "pure_en":
        ref_en_words = extract_en_words(expected)
        # Count unexpected CJK / Kana characters as token errors so e.g. "Can I have..." -> "想要红的" or "... 谢谢" is penalized!
        cjk_intrusions = re.findall(r"[\u3040-\u30FF\u4E00-\u9FFF]", raw)
        hyp_en_tokens = extract_en_words(raw) + cjk_intrusions
        if ref_en_words:
            dist = edit_distance_seq(ref_en_words, hyp_en_tokens)
            pure_en_wer = round(dist / len(ref_en_words), 3)
            pure_en_recall = round(lcs_length(ref_en_words, hyp_en_tokens) / len(ref_en_words), 3)
            if pure_en_wer > 0.40 or pure_en_recall < 0.6:
                errors.append("high_en_wer")
        pure_en_zh_fp = bool(RE_HAN_CHARS.search(raw)) or bool(has_chinese_bridge(raw, "en"))
        if pure_en_zh_fp:
            errors.append("false_positive_zh_flag")

    else:
        errors.append(f"unsupported_group:{group}")

    zh_sem = classify_zh_span_semantics(group, zh_target, raw, zh_tier, realized_ja_slot)
    if zh_sem["status"] == "polarity_inverted":
        errors.append("zh_polarity_inverted")
    elif zh_sem["status"] == "extra_zh_chars":
        errors.append("zh_extra_unannotated_chars")

    return {
        "group": group,
        "expected": expected,
        "rawTranscript": raw,
        "nonEmpty": non_empty,
        "zhTarget": zh_target or None,
        "zhMatchTier": zh_tier,
        "zhEditDist": zh_dist,
        "zhSpanStatus": zh_sem["status"],
        "zhRealizedSpan": zh_sem["realizedSpan"],
        "zhExtraChars": zh_sem["extraZhChars"],
        "zhPolarityInverted": zh_sem["polarityInverted"],
        "zhNeedsManualReview": zh_sem["needsManualReview"],
        "enContextWER": en_wer,
        "enContextRecall": en_recall,
        "jaContextCER": ja_cer,
        "jaContextRecall": ja_recall,
        "pureJaCER": pure_ja_cer,
        "pureJaZhFalsePositive": pure_ja_zh_fp,
        "pureEnWER": pure_en_wer,
        "pureEnRecall": pure_en_recall,
        "pureEnZhFalsePositive": pure_en_zh_fp,
        "errorTypes": errors,
    }


def summarize_asr_corpus(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate reference-based metrics and run anti-degeneracy integrity checks."""
    total = len(case_results)
    if total == 0:
        return {"total": 0, "integrityGatePassed": False, "gateFailures": ["empty_corpus"]}

    non_empty_cnt = sum(1 for c in case_results if c["nonEmpty"])
    non_empty_texts = {strip_punct(c["rawTranscript"]) for c in case_results if c["nonEmpty"]}
    unique_ratio = round(len(non_empty_texts) / max(1, total), 3)

    en_cases = [c for c in case_results if c["group"] == "en_zh"]
    ja_cases = [c for c in case_results if c["group"] == "ja_zh"]
    pure_ja = [c for c in case_results if c["group"] == "pure_ja"]
    pure_en = [c for c in case_results if c["group"] == "pure_en"]
    unknown_groups = [c["group"] for c in case_results if c["group"] not in ("en_zh", "ja_zh", "pure_ja", "pure_en")]

    def avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    en_wer = avg([c["enContextWER"] for c in en_cases if c["enContextWER"] is not None])
    en_rec = avg([c["enContextRecall"] for c in en_cases if c["enContextRecall"] is not None])
    ja_cer = avg([c["jaContextCER"] for c in ja_cases if c["jaContextCER"] is not None])
    ja_rec = avg([c["jaContextRecall"] for c in ja_cases if c["jaContextRecall"] is not None])
    pja_cer = avg([c["pureJaCER"] for c in pure_ja if c["pureJaCER"] is not None])
    pja_faithful = sum(1 for c in pure_ja if c["nonEmpty"] and (c["pureJaCER"] is not None and c["pureJaCER"] <= 0.35))
    pja_zh_fp = sum(1 for c in pure_ja if c["pureJaZhFalsePositive"])
    pen_wer = avg([c["pureEnWER"] for c in pure_en if c.get("pureEnWER") is not None])
    pen_rec = avg([c["pureEnRecall"] for c in pure_en if c.get("pureEnRecall") is not None])
    pen_faithful = sum(1 for c in pure_en if c["nonEmpty"] and (c.get("pureEnWER") is not None and c["pureEnWER"] <= 0.35) and not c.get("pureEnZhFalsePositive"))
    pen_zh_fp = sum(1 for c in pure_en if c.get("pureEnZhFalsePositive"))

    def count_tiers(items: list[dict[str, Any]]):
        exact = sum(1 for c in items if c["zhMatchTier"] == "exact_simplified")
        glyph = sum(1 for c in items if c["zhMatchTier"] in ("exact_simplified", "trad_glyph_normalized"))
        near = sum(1 for c in items if c["zhMatchTier"] == "near_1char_typo")
        exact_span = sum(1 for c in items if c.get("zhSpanStatus") == "exact_span")
        polarity_inv = sum(1 for c in items if c.get("zhSpanStatus") == "polarity_inverted")
        extra_zh = sum(1 for c in items if c.get("zhSpanStatus") == "extra_zh_chars")
        omitted_zh = sum(1 for c in items if c.get("zhSpanStatus") == "omitted_or_substituted")
        manual_rev = sum(1 for c in items if c.get("zhNeedsManualReview"))
        return {
            "total": len(items),
            "verbatimSimplifiedHits": exact,
            "glyphNormalizedHits": glyph,
            "near1CharTypoCount": near,
            "exactSpanHits": exact_span,
            "polarityInvertedCount": polarity_inv,
            "extraZhModifierCount": extra_zh,
            "omittedOrAssimilatedCount": omitted_zh,
            "manualSemanticReviewCount": manual_rev,
        }

    en_zh_tiers = count_tiers(en_cases)
    ja_zh_tiers = count_tiers(ja_cases)
    total_polarity_inv = en_zh_tiers["polarityInvertedCount"] + ja_zh_tiers["polarityInvertedCount"]

    gate_failures: list[str] = []
    non_empty_rate = round(non_empty_cnt / total, 3)
    if non_empty_rate < 0.85:
        gate_failures.append(f"non_empty_rate_too_low ({non_empty_rate} < 0.85)")
    if total >= 4 and unique_ratio < 0.50:
        gate_failures.append(f"constant_or_collapsed_outputs (unique_ratio={unique_ratio} < 0.50)")
    if en_cases and (en_rec < 0.70 or en_wer > 0.45):
        gate_failures.append(f"en_context_degraded (recall={en_rec}, wer={en_wer})")
    if ja_cases and ja_rec < 0.65:
        gate_failures.append(f"ja_context_degraded (recall={ja_rec} < 0.65)")
    if pure_ja and (pja_cer > 0.35 or pja_faithful < max(1, int(len(pure_ja) * 0.75))):
        gate_failures.append(f"pure_ja_transcription_degraded (avg_cer={pja_cer}, faithful={pja_faithful}/{len(pure_ja)})")
    if pure_ja and pja_zh_fp > 0:
        gate_failures.append(f"pure_ja_zh_false_positives ({pja_zh_fp})")
    if pure_en and (pen_wer > 0.35 or pen_rec < 0.70 or pen_faithful < max(1, int(len(pure_en) * 0.75))):
        gate_failures.append(f"pure_en_transcription_degraded (avg_wer={pen_wer}, recall={pen_rec}, faithful={pen_faithful}/{len(pure_en)})")
    if pure_en and pen_zh_fp > 0:
        gate_failures.append(f"pure_en_zh_false_positives ({pen_zh_fp})")
    if unknown_groups:
        gate_failures.append(f"unsupported_groups ({sorted(set(unknown_groups))})")
    if any(
        (c["group"] == "en_zh" and c["enContextWER"] is None)
        or (c["group"] == "ja_zh" and c["jaContextCER"] is None)
        or (c["group"] == "pure_ja" and c["pureJaCER"] is None)
        or (c["group"] == "pure_en" and c.get("pureEnWER") is None)
        for c in case_results
    ):
        gate_failures.append("missing_required_group_metric")
    if (en_cases or ja_cases) and (en_zh_tiers["glyphNormalizedHits"] + ja_zh_tiers["glyphNormalizedHits"]) == 0:
        gate_failures.append("zero_chinese_bridge_retention")
    if total_polarity_inv > 0:
        gate_failures.append(f"zh_polarity_inverted ({total_polarity_inv})")

    return {
        "total": total,
        "nonEmptyRate": non_empty_rate,
        "uniqueOutputRatio": unique_ratio,
        "enZh": {
            **en_zh_tiers,
            "avgEnContextWER": en_wer,
            "avgEnContextRecall": en_rec,
        },
        "jaZh": {
            **ja_zh_tiers,
            "avgJaContextCER": ja_cer,
            "avgJaContextRecall": ja_rec,
        },
        "pureJa": {
            "total": len(pure_ja),
            "faithfulCount": pja_faithful,
            "avgCER": pja_cer,
            "zhFalsePositives": pja_zh_fp,
        },
        "pureEn": {
            "total": len(pure_en),
            "faithfulCount": pen_faithful,
            "avgWER": pen_wer,
            "avgRecall": pen_rec,
            "zhFalsePositives": pen_zh_fp,
        },
        "integrityGatePassed": len(gate_failures) == 0,
        "gateFailures": gate_failures,
    }
