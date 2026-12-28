#!/usr/bin/env python3
"""
EchoTalk Phase 2.6 — Real-Microphone Human Code-Switching Corpus Recorder & 3-Process Sequential ASR Benchmark

Modes:
  1. Local 16kHz mono unclipped WAV recorder UI (http://127.0.0.1:3895):
       local-engine/.venv/bin/python scripts/phase26_human_corpus.py --record

  2. Full 36-utterance 3-model sequential benchmark (strictly ok=True ONLY when all 36 IDs & all 3 models succeed):
       HF_HUB_OFFLINE=1 local-engine/.venv/bin/python scripts/phase26_human_corpus.py --eval

  3. Single-WAV 3-model offline verification probe (Step 4 real-voice smoke check before recording all 36):
       HF_HUB_OFFLINE=1 local-engine/.venv/bin/python scripts/phase26_human_corpus.py --probe-wav local-engine/human_corpus/jz_01.wav

Each model runs in its own isolated OS subprocess (1 warmup pass + timed per-clip inference) and exits cleanly
to guarantee 100% unified-memory & Metal buffer reclamation between models.
"""

import argparse
import base64
import importlib.metadata
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "local-engine"))

DEFAULT_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
CORPUS_DIR = ROOT / "local-engine" / "human_corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

MAIN_VENV_PYTHON = ROOT / "local-engine" / ".venv" / "bin" / "python"
PHASE26_VENV_PYTHON = ROOT / "local-engine" / ".venv-phase26" / "bin" / "python"
MODELS_PHASE26_DIR = ROOT / "local-engine" / "models" / "phase26"
SENSEVOICE_DIR = Path(os.environ.get("ECHOTALK_SENSEVOICE_DIR", str(MODELS_PHASE26_DIR / "sensevoice-small-int8")))
QWEN3_ASR_DIR = Path(os.environ.get("ECHOTALK_QWEN_ASR_DIR", str(MODELS_PHASE26_DIR / "qwen3-asr-0.6b-bf16")))

MODEL_ORDER = [
    "whisper-large-v3-turbo",
    "SenseVoice-Small-int8",
    "Qwen3-ASR-0.6B-bf16",
    "hybrid-phase26-fixed",
    "hybrid-phase26-mixed",
]

# 36 natural, fixed-script real-life code-switching & control prompts (16 JA+ZH, 12 EN+ZH, 8 Pure-JA)
DEFAULT_PROMPTS: list[dict[str, Any]] = [
    # --- 16 JA+ZH Natural Intra-Sentential Code-Switching ---
    {
        "id": "jz_01", "group": "ja_zh", "lang": "ja",
        "text": "すみません、この近くに 充电的地方 はありますか？", "zh": "充电的地方",
        "parts": [["ja", "すみません、この近くに"], ["zh", "充电的地方"], ["ja", "はありますか"]],
        "rubyHtml": "すみません、この<ruby>近く<rt>ちかく</rt></ruby>に <ruby class='zh-chip'>充电的地方<rt>中文普通话</rt></ruby> はありますか？",
        "kanaGuide": "整句假名：すみません、この ちかく に 【中文：充电的地方】 はありますか？",
    },
    {
        "id": "jz_02", "group": "ja_zh", "lang": "ja",
        "text": "今日の電車、なんか 特别挤 ですね。", "zh": "特别挤",
        "parts": [["ja", "今日の電車、なんか"], ["zh", "特别挤"], ["ja", "ですね"]],
        "rubyHtml": "<ruby>今日<rt>きょう</rt></ruby>の<ruby>電車<rt>でんしゃ</rt></ruby>、なんか <ruby class='zh-chip'>特别挤<rt>中文普通话</rt></ruby> ですね。",
        "kanaGuide": "整句假名：きょう の でんしゃ、なんか 【中文：特别挤】 ですね。",
    },
    {
        "id": "jz_03", "group": "ja_zh", "lang": "ja",
        "text": "さっき言ったこと、ちょっと 忘词了、もう一回いいですか？", "zh": "忘词了",
        "parts": [["ja", "さっき言ったこと、ちょっと"], ["zh", "忘词了"], ["ja", "もう一回いいですか"]],
        "rubyHtml": "さっき<ruby>言<rt>い</rt></ruby>ったこと、ちょっと <ruby class='zh-chip'>忘词了<rt>中文普通话</rt></ruby>、もう<ruby>一回<rt>いっかい</rt></ruby>いいですか？",
        "kanaGuide": "整句假名：さっき いった こと、ちょっと 【中文：忘词了】、もう いっかい いいですか？",
    },
    {
        "id": "jz_04", "group": "ja_zh", "lang": "ja",
        "text": "このアプリで 外卖 を頼むことはできますか？", "zh": "外卖",
        "parts": [["ja", "このアプリで"], ["zh", "外卖"], ["ja", "を頼むことはできますか"]],
        "rubyHtml": "このアプリで <ruby class='zh-chip'>外卖<rt>中文普通话</rt></ruby> を<ruby>頼<rt>たの</rt></ruby>むことはできますか？",
        "kanaGuide": "整句假名：このアプリで 【中文：外卖】 を たのむ ことはできますか？",
    },
    {
        "id": "jz_05", "group": "ja_zh", "lang": "ja",
        "text": "エアコンの温度、少し 调低一点 してもいい？", "zh": "调低一点",
        "parts": [["ja", "エアコンの温度、少し"], ["zh", "调低一点"], ["ja", "してもいい"]],
        "rubyHtml": "エアコンの<ruby>温度<rt>おんど</rt></ruby>、<ruby>少<rt>すこ</rt></ruby>し <ruby class='zh-chip'>调低一点<rt>中文普通话</rt></ruby> してもいい？",
        "kanaGuide": "整句假名：エアコンの おんど、すこし 【中文：调低一点】 してもいい？",
    },
    {
        "id": "jz_06", "group": "ja_zh", "lang": "ja",
        "text": "明日の朝は 早起 しないといけないから、もう寝ます。", "zh": "早起",
        "parts": [["ja", "明日の朝は"], ["zh", "早起"], ["ja", "しないといけないから、もう寝ます"]],
        "rubyHtml": "<ruby>明日<rt>あした</rt></ruby>の<ruby>朝<rt>あさ</rt></ruby>は <ruby class='zh-chip'>早起<rt>中文普通话</rt></ruby> しないといけないから、もう<ruby>寝<rt>ね</rt></ruby>ます。",
        "kanaGuide": "整句假名：あした の あさ は 【中文：早起】 しないといけないから、もう ねます。",
    },
    {
        "id": "jz_07", "group": "ja_zh", "lang": "ja",
        "text": "この店のコーヒー、意外と 性价比很高 だよ。", "zh": "性价比很高",
        "parts": [["ja", "この店のコーヒー、意外と"], ["zh", "性价比很高"], ["ja", "だよ"]],
        "rubyHtml": "この<ruby>店<rt>みせ</rt></ruby>のコーヒー、<ruby>意外<rt>いがい</rt></ruby>と <ruby class='zh-chip'>性价比很高<rt>中文普通话</rt></ruby> だよ。",
        "kanaGuide": "整句假名：この みせ のコーヒー、いがい と 【中文：性价比很高】 だよ。",
    },
    {
        "id": "jz_08", "group": "ja_zh", "lang": "ja",
        "text": "荷物が重すぎて、ロッカーに 寄存 したいです。", "zh": "寄存",
        "parts": [["ja", "荷物が重すぎて、ロッカーに"], ["zh", "寄存"], ["ja", "したいです"]],
        "rubyHtml": "<ruby>荷物<rt>にもつ</rt></ruby>が<ruby>重<rt>おも</rt></ruby>すぎて、ロッカーに <ruby class='zh-chip'>寄存<rt>中文普通话</rt></ruby> したいです。",
        "kanaGuide": "整句假名：にもつ が おもすぎて、ロッカーに 【中文：寄存】 したいです。",
    },
    {
        "id": "jz_09", "group": "ja_zh", "lang": "ja",
        "text": "最近仕事が忙しくて、ずっと 加班 しています。", "zh": "加班",
        "parts": [["ja", "最近仕事が忙しくて、ずっと"], ["zh", "加班"], ["ja", "しています"]],
        "rubyHtml": "<ruby>最近<rt>さいきん</rt></ruby><ruby>仕事<rt>しごと</rt></ruby>が<ruby>忙<rt>いそが</rt></ruby>しくて、ずっと <ruby class='zh-chip'>加班<rt>中文普通话</rt></ruby> しています。",
        "kanaGuide": "整句假名：さいきん しごと が いそがしくて、ずっと 【中文：加班】 しています。",
    },
    {
        "id": "jz_10", "group": "ja_zh", "lang": "ja",
        "text": "すみません、レシートと 发票 をもらえますか？", "zh": "发票",
        "parts": [["ja", "すみません、レシートと"], ["zh", "发票"], ["ja", "をもらえますか"]],
        "rubyHtml": "すみません、レシートと <ruby class='zh-chip'>发票<rt>中文普通话</rt></ruby> をもらえますか？",
        "kanaGuide": "整句假名：すみません、レシートと 【中文：发票】 をもらえますか？",
    },
    {
        "id": "jz_11", "group": "ja_zh", "lang": "ja",
        "text": "日本のゴミ分別、最初は本当に 搞不清楚 でした。", "zh": "搞不清楚",
        "parts": [["ja", "日本のゴミ分別、最初は本当に"], ["zh", "搞不清楚"], ["ja", "でした"]],
        "rubyHtml": "<ruby>日本<rt>にほん</rt></ruby>のゴミ<ruby>分別<rt>ぶんべつ</rt></ruby>、<ruby>最初<rt>さいしょ</rt></ruby>は<ruby>本当<rt>ほんとう</rt></ruby>に <ruby class='zh-chip'>搞不清楚<rt>中文普通话</rt></ruby> でした。",
        "kanaGuide": "整句假名：にほん のゴミ ぶんべつ、さいしょ は ほんとう に 【中文：搞不清楚】 でした。",
    },
    {
        "id": "jz_12", "group": "ja_zh", "lang": "ja",
        "text": "ネットが遅くて、画面がずっと 卡住了。", "zh": "卡住了",
        "parts": [["ja", "ネットが遅くて、画面がずっと"], ["zh", "卡住了"]],
        "rubyHtml": "ネットが<ruby>遅<rt>おそ</rt></ruby>くて、<ruby>画面<rt>がめん</rt></ruby>がずっと <ruby class='zh-chip'>卡住了<rt>中文普通话</rt></ruby>。",
        "kanaGuide": "整句假名：ネットが おそくて、がめん がずっと 【中文：卡住了】。",
    },
    {
        "id": "jz_13", "group": "ja_zh", "lang": "ja",
        "text": "花粉の季節になると、毎日 过敏 でつらいです。", "zh": "过敏",
        "parts": [["ja", "花粉の季節になると、毎日"], ["zh", "过敏"], ["ja", "でつらいです"]],
        "rubyHtml": "<ruby>花粉<rt>かふん</rt></ruby>の<ruby>季節<rt>きせつ</rt></ruby>になると、<ruby>毎日<rt>まいにち</rt></ruby> <ruby class='zh-chip'>过敏<rt>中文普通话</rt></ruby> でつらいです。",
        "kanaGuide": "整句假名：かふん の きせつ になると、まいにち 【中文：过敏】 でつらいです。",
    },
    {
        "id": "jz_14", "group": "ja_zh", "lang": "ja",
        "text": "このシャツ、別のサイズに 换一下 できますか？", "zh": "换一下",
        "parts": [["ja", "このシャツ、別のサイズに"], ["zh", "换一下"], ["ja", "できますか"]],
        "rubyHtml": "このシャツ、<ruby>別<rt>べつ</rt></ruby>のサイズに <ruby class='zh-chip'>换一下<rt>中文普通话</rt></ruby> できますか？",
        "kanaGuide": "整句假名：このシャツ、べつ のサイズに 【中文：换一下】 できますか？",
    },
    {
        "id": "jz_15", "group": "ja_zh", "lang": "ja",
        "text": "週末は家で 躺平 して映画を見たいです。", "zh": "躺平",
        "parts": [["ja", "週末は家で"], ["zh", "躺平"], ["ja", "して映画を見たいです"]],
        "rubyHtml": "<ruby>週末<rt>しゅうまつ</rt></ruby>は<ruby>家<rt>いえ</rt></ruby>で <ruby class='zh-chip'>躺平<rt>中文普通话</rt></ruby> して<ruby>映画<rt>えいが</rt></ruby>を<ruby>見<rt>み</rt></ruby>たいです。",
        "kanaGuide": "整句假名：しゅうまつ は いえ で 【中文：躺平】 して えいが を みたい です。",
    },
    {
        "id": "jz_16", "group": "ja_zh", "lang": "ja",
        "text": "予約なしで入るのは、たぶん 不太可能 だと思います。", "zh": "不太可能",
        "parts": [["ja", "予約なしで入るのは、たぶん"], ["zh", "不太可能"], ["ja", "だと思います"]],
        "rubyHtml": "<ruby>予約<rt>よやく</rt></ruby>なしで<ruby>入<rt>はい</rt></ruby>るのは、たぶん <ruby class='zh-chip'>不太可能<rt>中文普通话</rt></ruby> だと<ruby>思<rt>おも</rt></ruby>います。",
        "kanaGuide": "整句假名：よやく なしで はいる のは、たぶん 【中文：不太可能】 だと おもいます。",
    },
    # --- 12 EN+ZH Natural Intra-Sentential Code-Switching ---
    {"id": "ez_01", "group": "en_zh", "lang": "en", "text": "Sorry I'm late, there was a huge 堵车 on the bridge.", "zh": "堵车", "parts": [["en", "Sorry I'm late, there was a huge"], ["zh", "堵车"], ["en", "on the bridge"]], "rubyHtml": "Sorry I'm late, there was a huge <ruby class='zh-chip'>堵车<rt>中文普通话</rt></ruby> on the bridge.", "kanaGuide": "读法：英文 + 【中文普通话：堵车】 + 英文"},
    {"id": "ez_02", "group": "en_zh", "lang": "en", "text": "Can I get this dish without 香菜, please?", "zh": "香菜", "parts": [["en", "Can I get this dish without"], ["zh", "香菜"], ["en", "please"]], "rubyHtml": "Can I get this dish without <ruby class='zh-chip'>香菜<rt>中文普通话</rt></ruby>, please?", "kanaGuide": "读法：英文 + 【中文普通话：香菜】 + 英文"},
    {"id": "ez_03", "group": "en_zh", "lang": "en", "text": "I need to 报销 these hotel receipts after the trip.", "zh": "报销", "parts": [["en", "I need to"], ["zh", "报销"], ["en", "these hotel receipts after the trip"]], "rubyHtml": "I need to <ruby class='zh-chip'>报销<rt>中文普通话</rt></ruby> these hotel receipts after the trip.", "kanaGuide": "读法：英文 + 【中文普通话：报销】 + 英文"},
    {"id": "ez_04", "group": "en_zh", "lang": "en", "text": "My laptop battery is 没电了, do you have a charger?", "zh": "没电了", "parts": [["en", "My laptop battery is"], ["zh", "没电了"], ["en", "do you have a charger"]], "rubyHtml": "My laptop battery is <ruby class='zh-chip'>没电了<rt>中文普通话</rt></ruby>, do you have a charger?", "kanaGuide": "读法：英文 + 【中文普通话：没电了】 + 英文"},
    {"id": "ez_05", "group": "en_zh", "lang": "en", "text": "The landlord asked for two months of 押金 upfront.", "zh": "押金", "parts": [["en", "The landlord asked for two months of"], ["zh", "押金"], ["en", "upfront"]], "rubyHtml": "The landlord asked for two months of <ruby class='zh-chip'>押金<rt>中文普通话</rt></ruby> upfront.", "kanaGuide": "读法：英文 + 【中文普通话：押金】 + 英文"},
    {"id": "ez_06", "group": "en_zh", "lang": "en", "text": "Let's AA制 for dinner tonight so it's simple.", "zh": "AA制", "parts": [["en", "Let's"], ["zh", "AA制"], ["en", "for dinner tonight so it's simple"]], "rubyHtml": "Let's <ruby class='zh-chip'>AA制<rt>中文普通话</rt></ruby> for dinner tonight so it's simple.", "kanaGuide": "读法：英文 + 【中文普通话：AA制（读作 A-A-制）】 + 英文"},
    {"id": "ez_07", "group": "en_zh", "lang": "en", "text": "I haven't 倒时差 yet, so I woke up at four in the morning.", "zh": "倒时差", "parts": [["en", "I haven't"], ["zh", "倒时差"], ["en", "yet, so I woke up at four in the morning"]], "rubyHtml": "I haven't <ruby class='zh-chip'>倒时差<rt>中文普通话</rt></ruby> yet, so I woke up at four in the morning.", "kanaGuide": "读法：英文 + 【中文普通话：倒时差】 + 英文"},
    {"id": "ez_08", "group": "en_zh", "lang": "en", "text": "Is there a 保修期 if this headphones cable breaks?", "zh": "保修期", "parts": [["en", "Is there a"], ["zh", "保修期"], ["en", "if this headphones cable breaks"]], "rubyHtml": "Is there a <ruby class='zh-chip'>保修期<rt>中文普通话</rt></ruby> if this headphones cable breaks?", "kanaGuide": "读法：英文 + 【中文普通话：保修期】 + 英文"},
    {"id": "ez_09", "group": "en_zh", "lang": "en", "text": "His explanation was kind of 敷衍, to be honest.", "zh": "敷衍", "parts": [["en", "His explanation was kind of"], ["zh", "敷衍"], ["en", "to be honest"]], "rubyHtml": "His explanation was kind of <ruby class='zh-chip'>敷衍<rt>中文普通话</rt></ruby>, to be honest.", "kanaGuide": "读法：英文 + 【中文普通话：敷衍】 + 英文"},
    {"id": "ez_10", "group": "en_zh", "lang": "en", "text": "Could we 改期 our meeting to Thursday afternoon?", "zh": "改期", "parts": [["en", "Could we"], ["zh", "改期"], ["en", "our meeting to Thursday afternoon"]], "rubyHtml": "Could we <ruby class='zh-chip'>改期<rt>中文普通话</rt></ruby> our meeting to Thursday afternoon?", "kanaGuide": "读法：英文 + 【中文普通话：改期】 + 英文"},
    {"id": "ez_11", "group": "en_zh", "lang": "en", "text": "This neighborhood feels very 有烟火气 at night.", "zh": "有烟火气", "parts": [["en", "This neighborhood feels very"], ["zh", "有烟火气"], ["en", "at night"]], "rubyHtml": "This neighborhood feels very <ruby class='zh-chip'>有烟火气<rt>中文普通话</rt></ruby> at night.", "kanaGuide": "读法：英文 + 【中文普通话：有烟火气】 + 英文"},
    {"id": "ez_12", "group": "en_zh", "lang": "en", "text": "I accidentally 剧透了 the ending of the movie to my friend.", "zh": "剧透了", "parts": [["en", "I accidentally"], ["zh", "剧透了"], ["en", "the ending of the movie to my friend"]], "rubyHtml": "I accidentally <ruby class='zh-chip'>剧透了<rt>中文普通话</rt></ruby> the ending of the movie to my friend.", "kanaGuide": "读法：英文 + 【中文普通话：剧透了】 + 英文"},
    # --- 8 Pure Japanese Controls (Kango, long vowels, geminates, particles) ---
    {
        "id": "pj_01", "group": "pure_ja", "lang": "ja",
        "text": "明日の会議の資料を準備しておきます。", "zh": "",
        "parts": [["ja", "明日の会議の資料を準備しておきます"]],
        "rubyHtml": "<ruby>明日<rt>あした</rt></ruby>の<ruby>会議<rt>かいぎ</rt></ruby>の<ruby>資料<rt>しりょう</rt></ruby>を<ruby>準備<rt>じゅんび</rt></ruby>しておきます。",
        "kanaGuide": "纯日语假名：あした の かいぎ の しりょう を じゅんび しておきます。",
    },
    {
        "id": "pj_02", "group": "pure_ja", "lang": "ja",
        "text": "駅前の切符売り場で新幹線の指定席を買った。", "zh": "",
        "parts": [["ja", "駅前の切符売り場で新幹線の指定席を買った"]],
        "rubyHtml": "<ruby>駅前<rt>えきまえ</rt></ruby>の<ruby>切符<rt>きっぷ</rt></ruby><ruby>売<rt>う</rt></ruby>り<ruby>場<rt>ば</rt></ruby>で<ruby>新幹線<rt>しんかんせん</rt></ruby>の<ruby>指定席<rt>していせき</rt></ruby>を<ruby>買<rt>か</rt></ruby>った。",
        "kanaGuide": "纯日语假名：えきまえ の きっぷ うりば で しんかんせん の していせき を かった。",
    },
    {
        "id": "pj_03", "group": "pure_ja", "lang": "ja",
        "text": "基本的な動作は問題なく確認できました。", "zh": "",
        "parts": [["ja", "基本的な動作は問題なく確認できました"]],
        "rubyHtml": "<ruby>基本的<rt>きほんてき</rt></ruby>な<ruby>動作<rt>どうさ</rt></ruby>は<ruby>問題<rt>もんだい</rt></ruby>なく<ruby>確認<rt>かくにん</rt></ruby>できました。",
        "kanaGuide": "纯日语假名：きほんてき な どうさ は もんだい なく かくにん できました。",
    },
    {
        "id": "pj_04", "group": "pure_ja", "lang": "ja",
        "text": "おばあさんは毎朝公園を散歩しています。", "zh": "",
        "parts": [["ja", "おばあさんは毎朝公園を散歩しています"]],
        "rubyHtml": "おばあさんは<ruby>毎朝<rt>まいあさ</rt></ruby><ruby>公園<rt>こうえん</rt></ruby>を<ruby>散歩<rt>さんぽ</rt></ruby>しています。",
        "kanaGuide": "纯日语假名：おばあさんは まいあさ こうえん を さんぽ しています。",
    },
    {
        "id": "pj_05", "group": "pure_ja", "lang": "ja",
        "text": "クレジットカードで一括払いお願いします。", "zh": "",
        "parts": [["ja", "クレジットカードで一括払いお願いします"]],
        "rubyHtml": "クレジットカードで<ruby>一括払<rt>いっかつばら</rt></ruby>いお<ruby>願<rt>ねが</rt></ruby>いします。",
        "kanaGuide": "纯日语假名：クレジットカードで いっかつばらい おねがいします。",
    },
    {
        "id": "pj_06", "group": "pure_ja", "lang": "ja",
        "text": "天気が良ければ、週末に京都へ出かけたいです。", "zh": "",
        "parts": [["ja", "天気が良ければ、週末に京都へ出かけたいです"]],
        "rubyHtml": "<ruby>天気<rt>てんき</rt></ruby>が<ruby>良<rt>よ</rt></ruby>ければ、<ruby>週末<rt>しゅうまつ</rt></ruby>に<ruby>京都<rt>きょうと</rt></ruby>へ<ruby>出<rt>で</rt></ruby>かけたいです。",
        "kanaGuide": "纯日语假名：てんき が よければ、しゅうまつ に きょうと へ でかけたい です。",
    },
    {
        "id": "pj_07", "group": "pure_ja", "lang": "ja",
        "text": "ご不明な点がございましたら、遠慮なくお知らせください。", "zh": "",
        "parts": [["ja", "ご不明な点がございましたら、遠慮なくお知らせください"]],
        "rubyHtml": "ご<ruby>不明<rt>ふめい</rt></ruby>な<ruby>点<rt>てん</rt></ruby>がございましたら、<ruby>遠慮<rt>えんりょ</rt></ruby>なくお<ruby>知<rt>し</rt></ruby>らせください。",
        "kanaGuide": "纯日语假名：ご ふめい な てん がございましたら、えんりょ なく おしらせ ください。",
    },
    {
        "id": "pj_08", "group": "pure_ja", "lang": "ja",
        "text": "図書館で借りた雑誌を来週までに返却します。", "zh": "",
        "parts": [["ja", "図書館で借りた雑誌を来週までに返却します"]],
        "rubyHtml": "<ruby>図書館<rt>としょかん</rt></ruby>で<ruby>借<rt>か</rt></ruby>りた<ruby>雑誌<rt>ざっし</rt></ruby>を<ruby>来週<rt>らいしゅう</rt></ruby>までに<ruby>返却<rt>へんきゃく</rt></ruby>します。",
        "kanaGuide": "纯日语假名：としょかん で かりた ざっし を らいしゅう までに へんきゃく します。",
    },
]


def load_manifest() -> dict[str, Any]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        # Always keep canonical fixed prompts aligned with DEFAULT_PROMPTS
        data["prompts"] = DEFAULT_PROMPTS
        data.setdefault("recordings", {})
        return data
    init = {"createdAt": int(time.time() * 1000), "prompts": DEFAULT_PROMPTS, "recordings": {}}
    MANIFEST_PATH.write_text(json.dumps(init, ensure_ascii=False, indent=2), encoding="utf-8")
    return init


def save_manifest(data: dict[str, Any]) -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    data["prompts"] = DEFAULT_PROMPTS
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def _pkg_ver(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return "unknown"


def _make_warmup_wav() -> str:
    tf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tf.close()
    sf.write(tf.name, np.zeros(16000, dtype=np.int16), 16000, subtype="PCM_16", format="WAV")
    return tf.name


def _load_wav_16k_float32(wav_path: str) -> np.ndarray:
    samples, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1).astype(np.float32)
    if sr != 16000 and len(samples) > 0:
        out_len = int(round(len(samples) * 16000.0 / sr))
        samples = np.interp(
            np.linspace(0.0, len(samples) - 1, out_len),
            np.arange(len(samples)),
            samples,
        ).astype(np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32)


def run_isolated_worker(model_key: str, job_json_path: str, out_json_path: str) -> int:
    """
    Isolated single-model worker process (zero web/eval dependencies):
      1. Loads strictly from local cache/directory under HF_HUB_OFFLINE=1
      2. Runs exactly 1 warmup inference on 1.0s silence WAV (excluded from latency stats)
      3. Transcribes every WAV in job['items'] preserving empty transcripts ("") intact
      4. Writes structured JSON and exits OS process so 100% of memory/Metal is reclaimed
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    job = json.loads(Path(job_json_path).read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = job["items"]
    proc = psutil.Process(os.getpid())
    warmup_wav = _make_warmup_wav()

    try:
        t_load0 = time.perf_counter()
        version_info = ""
        use_mlx = False

        if model_key == "whisper-large-v3-turbo":
            import mlx.core as mx
            import mlx_whisper

            use_mlx = True
            version_info = f"mlx-whisper=={_pkg_ver('mlx-whisper')} (mlx=={_pkg_ver('mlx')})"
            _ = mlx_whisper.transcribe(_load_wav_16k_float32(warmup_wav), path_or_hf_repo=DEFAULT_WHISPER_MODEL, temperature=0.0)
            load_and_warmup_ms = round((time.perf_counter() - t_load0) * 1000, 1)
            mx.reset_peak_memory()

            def infer_fn(wav_path: str, lang: str) -> str:
                init_prompt = (
                    "こんにちは、今天は日本語と中文で話します。"
                    if lang == "ja"
                    else "Hello, 今天 we speak English mixed with 中文."
                )
                audio_16k = _load_wav_16k_float32(wav_path)
                out = mlx_whisper.transcribe(
                    audio_16k,
                    path_or_hf_repo=DEFAULT_WHISPER_MODEL,
                    initial_prompt=init_prompt,
                    condition_on_previous_text=False,
                    temperature=0.0,
                )
                return (out.get("text") or "").strip()

        elif model_key == "SenseVoice-Small-int8":
            from funasr_onnx import SenseVoiceSmall

            req_files = ["model_quant.onnx", "config.yaml", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"]
            missing = [f for f in req_files if not (SENSEVOICE_DIR / f).exists()]
            if missing:
                raise RuntimeError(f"Missing local SenseVoice int8 files in {SENSEVOICE_DIR}: {missing}")

            version_info = f"funasr-onnx=={_pkg_ver('funasr-onnx')} (onnxruntime=={_pkg_ver('onnxruntime')})"
            sv_model = SenseVoiceSmall(str(SENSEVOICE_DIR), batch_size=1, quantize=True)
            _ = sv_model([warmup_wav], language="auto", use_itn=True)
            load_and_warmup_ms = round((time.perf_counter() - t_load0) * 1000, 1)

            def infer_fn(wav_path: str, _lang: str) -> str:
                res = sv_model([wav_path], language="auto", use_itn=True)
                raw_sv = res[0] if isinstance(res, list) and res else ("" if not res else str(res))
                return re.sub(r"<\|[^|>]+\|>", "", raw_sv).strip()

        elif model_key == "Qwen3-ASR-0.6B-bf16":
            import mlx.core as mx
            from qwen3_asr_mlx import Qwen3ASR

            use_mlx = True
            if not QWEN3_ASR_DIR.is_dir() or not (QWEN3_ASR_DIR / "config.json").exists():
                raise RuntimeError(f"Missing local Qwen3-ASR-0.6B directory at {QWEN3_ASR_DIR}")

            version_info = f"qwen3-asr-mlx=={_pkg_ver('qwen3-asr-mlx')} (mlx=={_pkg_ver('mlx')})"
            q_model = Qwen3ASR.from_pretrained(QWEN3_ASR_DIR)
            _ = q_model.transcribe(warmup_wav)
            load_and_warmup_ms = round((time.perf_counter() - t_load0) * 1000, 1)
            mx.reset_peak_memory()

            def infer_fn(wav_path: str, _lang: str):
                res = q_model.transcribe(str(wav_path))
                return (res.text or "").strip(), {}

        elif model_key in ("hybrid-phase26-fixed", "hybrid-phase26-mixed"):
            import mlx.core as mx
            sys.path.insert(0, str(ROOT / "local-engine"))
            from hybrid_asr_worker import HybridASREngine

            use_mlx = True
            h_engine = HybridASREngine()
            load_and_warmup_ms = round((time.perf_counter() - t_load0) * 1000, 1)
            mx.reset_peak_memory()
            version_info = (
                f"hybrid-phase26({h_engine.consensus_mode}): "
                f"funasr-onnx=={_pkg_ver('funasr-onnx')} + qwen3-asr-mlx=={_pkg_ver('qwen3-asr-mlx')}"
            )
            force_mixed = model_key == "hybrid-phase26-mixed"

            def infer_fn(wav_path: str, lang: str):
                wf = _load_wav_16k_float32(wav_path)
                out = h_engine.transcribe(wf, "mixed" if force_mixed else lang)
                extra = {
                    "route": out.get("route", ""),
                    "mixedDetected": out.get("mixedDetected", ""),
                    "consensusMode": out.get("consensusMode", ""),
                    "probes": out.get("probes", 0),
                    "replaced": out.get("replaced", []),
                    "slots": out.get("slots", []),
                }
                return (out.get("text") or "").strip(), extra

        else:
            raise ValueError(f"Unknown model key: {model_key}")

        outputs: list[dict[str, Any]] = []
        lats: list[float] = []
        for it in items:
            t0 = time.perf_counter()
            inf_res = infer_fn(it["wavPath"], it["lang"])
            if isinstance(inf_res, tuple):
                raw_txt, extra_meta = inf_res
            else:
                raw_txt, extra_meta = inf_res, {}
            lat_ms = round((time.perf_counter() - t0) * 1000, 1)
            lats.append(lat_ms)
            outputs.append({
                "id": it["id"],
                "wavPath": it["wavPath"],
                "rawTranscript": raw_txt,
                "latencyMs": lat_ms,
                **extra_meta,
            })

        mem_info: dict[str, Any] = {"rssMb": round(proc.memory_info().rss / (1024 * 1024), 1)}
        if use_mlx:
            import mlx.core as mx
            mem_info["metalPeakMb"] = round(mx.get_peak_memory() / (1024 * 1024), 1)

        payload: dict[str, Any] = {
            "status": "BENCHMARKED",
            "model": model_key,
            "version": version_info,
            "warmupRuns": 1,
            "loadAndWarmupMs": load_and_warmup_ms,
            "count": len(outputs),
            "latencyMs": {
                "avg": round(statistics.mean(lats), 1) if lats else 0.0,
                "p50": percentile(lats, 50),
                "p95": percentile(lats, 95),
                "max": round(max(lats), 1) if lats else 0.0,
                "over1000MsCount": sum(1 for x in lats if x > 1000.0),
            },
            "memoryMb": mem_info,
            "rawOutputs": outputs,
        }
        Path(out_json_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        err_payload = {"status": "FAILED", "model": model_key, "error": str(exc)}
        Path(out_json_path).write_text(json.dumps(err_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1
    finally:
        try:
            os.remove(warmup_wav)
        except OSError:
            pass


def _worker_python_for(model_key: str) -> Path:
    if model_key == "whisper-large-v3-turbo":
        return MAIN_VENV_PYTHON if MAIN_VENV_PYTHON.exists() else Path(sys.executable)
    return PHASE26_VENV_PYTHON if PHASE26_VENV_PYTHON.exists() else Path(sys.executable)


def _dispatch_three_models(items: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Run all 3 models sequentially in separate OS processes, then evaluate all outputs uniformly."""
    from asr_eval import evaluate_asr_case, summarize_asr_corpus

    models_out: dict[str, Any] = {}
    errors: list[str] = []
    items_by_id = {it["id"]: it for it in items}

    with tempfile.TemporaryDirectory(prefix="echotalk-p26-eval-") as tmpdir:
        job_path = Path(tmpdir) / "job.json"
        job_path.write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")

        for mkey in MODEL_ORDER:
            py_bin = _worker_python_for(mkey)
            out_path = Path(tmpdir) / f"{mkey}.json"
            if not py_bin.exists():
                models_out[mkey] = {"status": "NOT_EXECUTED", "error": f"Python interpreter missing: {py_bin}"}
                errors.append(f"{mkey}: missing interpreter {py_bin}")
                continue

            env = os.environ.copy()
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            proc = subprocess.run(
                [str(py_bin), str(Path(__file__).resolve()), "--worker-model", mkey, "--worker-job", str(job_path), "--worker-out", str(out_path)],
                env=env,
                capture_output=True,
                text=True,
            )
            if out_path.exists():
                res = json.loads(out_path.read_text(encoding="utf-8"))
            else:
                res = {"status": "FAILED", "error": (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()}

            if proc.returncode == 0 and res.get("status") == "BENCHMARKED":
                raw_list = res.pop("rawOutputs", [])
                cases = []
                for ro in raw_list:
                    it = items_by_id[ro["id"]]
                    raw_txt = ro.get("rawTranscript") or ""
                    if it.get("hasReference"):
                        ev = evaluate_asr_case(
                            it["group"],
                            it["text"],
                            [(a, b) for a, b in it["parts"]],
                            it["zh"],
                            raw_txt,
                        )
                        ev["id"] = it["id"]
                        ev["latencyMs"] = ro["latencyMs"]
                        for opt_k in ("route", "mixedDetected", "consensusMode", "probes", "replaced", "slots"):
                            if opt_k in ro:
                                ev[opt_k] = ro[opt_k]
                        cases.append(ev)
                    else:
                        cases.append({
                            "id": it["id"],
                            "wavPath": it["wavPath"],
                            "rawTranscript": raw_txt,
                            "nonEmpty": bool(raw_txt.strip()),
                            "latencyMs": ro["latencyMs"],
                        })
                res["cases"] = cases
                if items and items[0].get("hasReference"):
                    res["metrics"] = summarize_asr_corpus(cases)

            models_out[mkey] = res
            if proc.returncode != 0 or res.get("status") != "BENCHMARKED" or res.get("count") != len(items):
                errors.append(f"{mkey}: {res.get('error') or 'incomplete execution'}")

    return models_out, errors


def evaluate_full_corpus() -> dict[str, Any]:
    """
    Full 36-clip human corpus evaluation.
    Strictly returns ok=True ONLY when ALL 36 canonical prompt IDs have valid WAV files AND ALL 3 models succeed!
    """
    manifest = load_manifest()
    recs = manifest.get("recordings", {})

    items: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for prm in DEFAULT_PROMPTS:
        pid = prm["id"]
        meta = recs.get(pid)
        wav_path = (CORPUS_DIR / meta["wavFile"]) if (meta and meta.get("wavFile")) else None
        if not wav_path or not wav_path.exists():
            missing_ids.append(pid)
            continue
        items.append({
            "id": pid,
            "group": prm["group"],
            "lang": prm["lang"],
            "text": prm["text"],
            "zh": prm["zh"],
            "parts": prm["parts"],
            "wavPath": str(wav_path),
            "hasReference": True,
        })

    if not items:
        return {
            "ok": False,
            "evaluationComplete": False,
            "expectedClips": len(DEFAULT_PROMPTS),
            "recordedClips": 0,
            "missingPromptIds": missing_ids,
            "error": f"No human WAV recordings found in {CORPUS_DIR}. Record clips via --record first.",
        }

    models_out, model_errors = _dispatch_three_models(items)
    incomplete_reasons: list[str] = []
    if missing_ids:
        incomplete_reasons.append(f"missing_{len(missing_ids)}_of_{len(DEFAULT_PROMPTS)}_recordings: {missing_ids}")
    incomplete_reasons.extend(model_errors)

    all_complete = (len(missing_ids) == 0) and (len(model_errors) == 0) and (len(items) == len(DEFAULT_PROMPTS))
    report = {
        "ok": all_complete,
        "evaluationComplete": all_complete,
        "expectedClips": len(DEFAULT_PROMPTS),
        "recordedClips": len(items),
        "missingPromptIds": missing_ids,
        "incompleteReasons": incomplete_reasons,
        "models": models_out,
    }
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    (CORPUS_DIR / "latest_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def probe_single_wav(wav_path_str: str, prompt_id: str = "") -> dict[str, Any]:
    """Run all 3 isolated model subprocesses offline on a single WAV file (Step 4 verification)."""
    wav_path = Path(wav_path_str).resolve()
    if not wav_path.exists():
        return {"ok": False, "error": f"WAV file does not exist: {wav_path}"}

    info = sf.info(str(wav_path))
    prompts_by_id = {p["id"]: p for p in DEFAULT_PROMPTS}
    inferred_id = prompt_id or wav_path.stem
    prm = prompts_by_id.get(inferred_id)

    if prm:
        item = {
            "id": prm["id"],
            "group": prm["group"],
            "lang": prm["lang"],
            "text": prm["text"],
            "zh": prm["zh"],
            "parts": prm["parts"],
            "wavPath": str(wav_path),
            "hasReference": True,
        }
    else:
        item = {
            "id": inferred_id,
            "lang": "ja",
            "wavPath": str(wav_path),
            "hasReference": False,
        }

    models_out, model_errors = _dispatch_three_models([item])
    probe_ok = len(model_errors) == 0
    return {
        "mode": "single_wav_probe",
        "probeAllThreeModelsSucceeded": probe_ok,
        "full36CorpusEvalComplete": False,
        "wavInfo": {
            "path": str(wav_path),
            "sampleRate": info.samplerate,
            "channels": info.channels,
            "subtype": info.subtype,
            "durationSec": round(info.duration, 2),
        },
        "prompt": prm,
        "errors": model_errors,
        "models": models_out,
    }


RECORDER_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>EchoTalk Phase 2.6 真人自然混说语料采集器</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background:#0f172a; color:#f8fafc; max-width:860px; margin:28px auto; padding:0 18px; }
  .card { background:#1e293b; border:1px solid #334155; border-radius:14px; padding:20px; margin-bottom:16px; }
  .tag { display:inline-block; padding:3px 9px; border-radius:99px; font-size:12px; font-weight:700; background:#334155; }
  .tag.ja_zh { background:#7c3aed; } .tag.en_zh { background:#0284c7; } .tag.pure_ja { background:#059669; }
  .prompt-text { font-size:26px; font-weight:800; margin:20px 0 12px; line-height:2.15; letter-spacing:0.3px; }
  .prompt-text ruby { ruby-position: over; }
  .prompt-text rt { font-size:13px; font-weight:700; color:#38bdf8; letter-spacing:0.5px; }
  .prompt-text ruby.zh-chip { background:rgba(245,158,11,0.18); border:1px solid #f59e0b; color:#fde68a; padding:2px 9px; border-radius:8px; margin:0 3px; }
  .prompt-text ruby.zh-chip rt { color:#fbbf24; font-size:11.5px; }
  .kana-guide { font-size:15px; color:#cbd5e1; background:#0f172a; border:1px solid #334155; border-radius:10px; padding:10px 14px; margin-bottom:14px; line-height:1.6; }
  button { cursor:pointer; border:none; border-radius:10px; padding:10px 16px; font-size:14px; font-weight:700; background:#334155; color:#fff; }
  button.primary { background:#2563eb; } button.rec { background:#dc2626; }
  button:disabled { opacity:0.45; cursor:not-allowed; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(74px, 1fr)); gap:6px; }
  .slot { padding:7px 4px; text-align:center; border-radius:8px; font-size:12px; background:#0f172a; border:1px solid #334155; cursor:pointer; }
  .slot.done { border-color:#10b981; color:#34d399; } .slot.cur { background:#2563eb; color:#fff; }
</style>
</head>
<body>
  <h2>🎙 EchoTalk Phase 2.6 真人混说录音采集（16kHz 单声道无损测量 WAV）</h2>
  <p style="color:#94a3b8;font-size:13.5px;">按 <strong>空格键</strong> 开始/结束录音。请按题面自然朗读；<strong>若读错或漏词，留在本题或点回本题重新按空格重录即可覆盖</strong>。所有录音仅保存在本机 <code>local-engine/human_corpus/</code>（已加入 .gitignore，绝不上传）。</p>
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <div><span id="p-tag" class="tag"></span> <strong id="p-idx" style="margin-left:8px;"></strong></div>
      <div id="p-progress" style="color:#34d399;font-weight:700;"></div>
    </div>
    <div class="prompt-text" id="p-text"></div>
    <div class="kana-guide" id="p-kana"></div>
    <div style="display:flex;gap:10px;align-items:center;margin-top:16px;flex-wrap:wrap;">
      <button id="btn-rec" class="primary">🎙 点击录音（或按空格）</button>
      <button id="btn-play" disabled>▶ 回放本条</button>
      <button id="btn-prev">← 上一条</button>
      <button id="btn-next">下一条 →</button>
      <span id="rec-status" style="color:#94a3b8;font-size:13px;"></span>
    </div>
  </div>
  <div class="card">
    <div style="font-size:13px;color:#94a3b8;margin-bottom:8px;">题库列表（绿框 = 已录制）：</div>
    <div class="grid" id="slot-grid"></div>
  </div>
<script>
let state = { prompts: [], recordings: {} }, idx = 0, recording = false, saving = false, audioCtx = null, stream = null, proc = null, chunks = [];
const $ = (id) => document.getElementById(id);

function encodeWav16k(floatChunks, inRate) {
  const ratio = inRate / 16000;
  let flatLen = 0; for (const c of floatChunks) flatLen += c.length;
  const flat = new Float32Array(flatLen);
  let off = 0; for (const c of floatChunks) { flat.set(c, off); off += c.length; }
  const outLen = Math.floor(flat.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio, i0 = Math.floor(pos), frac = pos - i0;
    const s = flat[i0] + (flat[Math.min(flat.length - 1, i0 + 1)] - flat[i0]) * frac;
    pcm[i] = Math.max(-32768, Math.min(32767, Math.round(s * 32767)));
  }
  const buf = new ArrayBuffer(44 + pcm.length * 2), v = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  ws(0,'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); ws(8,'WAVE'); ws(12,'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, 16000, true); v.setUint32(28, 32000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  ws(36,'data'); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) v.setInt16(44 + i * 2, pcm[i], true);
  return { blob: new Blob([buf], { type: 'audio/wav' }), dur: pcm.length / 16000 };
}

function render(statusOverride = '') {
  const p = state.prompts[idx]; if (!p) return;
  const rec = state.recordings[p.id];
  $('p-tag').textContent = p.group.toUpperCase(); $('p-tag').className = 'tag ' + p.group;
  $('p-idx').textContent = `${idx + 1} / ${state.prompts.length} (${p.id})`;
  $('p-progress').textContent = `已录 ${Object.keys(state.recordings).length} / ${state.prompts.length} 条`;
  if (p.rubyHtml) { $('p-text').innerHTML = p.rubyHtml; } else { $('p-text').textContent = p.text; }
  $('p-kana').textContent = p.kanaGuide || '';
  $('p-kana').style.display = p.kanaGuide ? 'block' : 'none';
  $('btn-play').disabled = !rec;
  $('rec-status').textContent = statusOverride || (rec ? `✅ 已保存 (${rec.durationSec}s)` : '尚未录制');
  $('slot-grid').innerHTML = state.prompts.map((x, i) =>
    `<div class="slot ${state.recordings[x.id] ? 'done' : ''} ${i === idx ? 'cur' : ''}" onclick="jump(${i})">${x.id}</div>`
  ).join('');
}
window.jump = (i) => { if (!recording && !saving) { idx = i; render(); } };

async function toggleRec() {
  if (saving) return;
  if (!recording) {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } });
    audioCtx = new AudioContext(); chunks = [];
    const src = audioCtx.createMediaStreamSource(stream);
    proc = audioCtx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (e) => { if (recording) chunks.push(new Float32Array(e.inputBuffer.getChannelData(0))); };
    const mute = audioCtx.createGain(); mute.gain.value = 0;
    src.connect(proc); proc.connect(mute); mute.connect(audioCtx.destination);
    recording = true;
    $('btn-rec').textContent = '⏹ 结束并保存（空格）'; $('btn-rec').className = 'rec';
    $('rec-status').textContent = '🔴 正在录制原始无损单声道…';
    return;
  }
  recording = false;
  const sr = audioCtx.sampleRate;
  proc.disconnect(); stream.getTracks().forEach(t => t.stop()); await audioCtx.close();
  $('btn-rec').textContent = '🎙 点击录音（或按空格）'; $('btn-rec').className = 'primary';
  const wav = encodeWav16k(chunks, sr);
  if (wav.dur < 0.35) { render('⚠ 录音太短，未保存（原有录音已保留）'); return; }

  saving = true;
  $('rec-status').textContent = '正在保存 WAV…';
  try {
    const b64 = await new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(String(r.result).split(',')[1]);
      r.onerror = rej;
      r.readAsDataURL(wav.blob);
    });
    const p = state.prompts[idx];
    const httpRes = await fetch('/api/save', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ id: p.id, wavBase64: b64, durationSec: Number(wav.dur.toFixed(2)) })
    });
    if (!httpRes.ok) {
      const errText = await httpRes.text();
      render(`❌ 保存失败 (HTTP ${httpRes.status})：${errText.slice(0, 80)}`);
      return;
    }
    const resp = await httpRes.json();
    if (!resp || !resp.ok || !resp.manifest) {
      render(`❌ 保存失败：${resp?.error || '返回异常'}`);
      return;
    }
    state = resp.manifest;
    if (idx < state.prompts.length - 1) idx++;
    render();
  } catch (err) {
    render(`❌ 保存异常：${err?.message || err}`);
  } finally {
    saving = false;
  }
}

$('btn-rec').onclick = toggleRec;
$('btn-prev').onclick = () => { if (!recording && !saving && idx > 0) { idx--; render(); } };
$('btn-next').onclick = () => { if (!recording && !saving && idx < state.prompts.length - 1) { idx++; render(); } };
$('btn-play').onclick = () => { const p = state.prompts[idx]; if (state.recordings[p.id]) new Audio(`/api/wav/${p.id}?t=${Date.now()}`).play(); };
document.addEventListener('keydown', (e) => { if (e.code === 'Space') { e.preventDefault(); toggleRec(); } });
fetch('/api/manifest').then(r => r.json()).then(d => {
  state = d;
  const nextIdx = (d.prompts || []).findIndex(p => !(d.recordings || {})[p.id]);
  if (nextIdx >= 0) idx = nextIdx;
  render();
});
</script>
</body>
</html>
"""


def create_recorder_app(corpus_dir: Path | None = None):
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
    from pydantic import BaseModel

    target_dir = corpus_dir or CORPUS_DIR
    manifest_file = target_dir / "manifest.json"
    prompts_by_id = {p["id"]: p for p in DEFAULT_PROMPTS}

    def _load() -> dict[str, Any]:
        target_dir.mkdir(parents=True, exist_ok=True)
        if manifest_file.exists():
            d = json.loads(manifest_file.read_text(encoding="utf-8"))
            d["prompts"] = DEFAULT_PROMPTS
            d.setdefault("recordings", {})
            return d
        init = {"createdAt": int(time.time() * 1000), "prompts": DEFAULT_PROMPTS, "recordings": {}}
        manifest_file.write_text(json.dumps(init, ensure_ascii=False, indent=2), encoding="utf-8")
        return init

    def _save(d: dict[str, Any]) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        d["prompts"] = DEFAULT_PROMPTS
        tmp = manifest_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(manifest_file)

    class SaveReq(BaseModel):
        id: str
        wavBase64: str
        durationSec: float

    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return RECORDER_HTML

    @app.get("/api/manifest")
    def get_manifest():
        return _load()

    @app.get("/api/wav/{pid}")
    def get_wav(pid: str):
        m = _load()
        rec = m.get("recordings", {}).get(pid)
        if not rec:
            return HTMLResponse("not found", status_code=404)
        wav_file = target_dir / rec["wavFile"]
        if not wav_file.exists():
            return HTMLResponse("missing wav", status_code=404)
        return FileResponse(wav_file, media_type="audio/wav")

    @app.post("/api/save")
    def save_clip(req: SaveReq):
        if req.id not in prompts_by_id:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"Unknown prompt id: {req.id}"})
        try:
            raw_bytes = base64.b64decode(req.wavBase64)
            info = sf.info(io.BytesIO(raw_bytes))
        except Exception as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"Invalid WAV payload: {exc}"})
        if info.format != "WAV" or info.subtype != "PCM_16" or info.samplerate != 16000 or info.channels != 1 or info.frames < 4000:
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "error": f"Expected 16kHz mono PCM_16 WAV >=0.25s, got {info.format}/{info.subtype} {info.samplerate}Hz ch={info.channels}",
                },
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{req.id}.wav"
        tmp_wav = target_dir / f"{fname}.tmp"
        tmp_wav.write_bytes(raw_bytes)
        tmp_wav.replace(target_dir / fname)

        m = _load()
        m.setdefault("recordings", {})[req.id] = {
            "wavFile": fname,
            "text": prompts_by_id[req.id]["text"],
            "durationSec": round(info.duration, 2),
            "recordedAt": int(time.time() * 1000),
        }
        _save(m)
        return {"ok": True, "manifest": m}

    return app


def run_recorder_server(port: int) -> None:
    import uvicorn

    app = create_recorder_app(CORPUS_DIR)
    print(f"🎙 Phase 2.6 Human Corpus Recorder listening at http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def main() -> int:
    parser = argparse.ArgumentParser(description="EchoTalk Phase 2.6 Human Corpus Recorder & 3-Process Sequential ASR Evaluator")
    parser.add_argument("--record", action="store_true", help="Start local WebAudio 16kHz recorder on 127.0.0.1")
    parser.add_argument("--eval", action="store_true", help="Run full 36-clip 3-model sequential benchmark")
    parser.add_argument("--probe-wav", type=str, default="", help="Run all 3 isolated models offline on a single WAV file")
    parser.add_argument("--prompt-id", type=str, default="", help="Optional prompt ID for --probe-wav")
    parser.add_argument("--port", type=int, default=3895, help="Local port for --record UI (default: 3895)")

    # Internal isolated subprocess worker flags
    parser.add_argument("--worker-model", type=str, default="")
    parser.add_argument("--worker-job", type=str, default="")
    parser.add_argument("--worker-out", type=str, default="")
    args = parser.parse_args()

    if args.worker_model:
        return run_isolated_worker(args.worker_model, args.worker_job, args.worker_out)

    if args.probe_wav:
        rep = probe_single_wav(args.probe_wav, args.prompt_id)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep.get("probeAllThreeModelsSucceeded") else 1

    if args.eval:
        rep = evaluate_full_corpus()
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep.get("ok") else 1

    run_recorder_server(args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
