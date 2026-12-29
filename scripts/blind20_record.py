#!/usr/bin/env python3
"""EchoTalk 独立 20 条真人自然盲测录音器（端口 3896）。仅录音与回放，不加载模型、不评分。
从 EchoTalk 仓库根目录运行:
  local-engine/.venv/bin/python scripts/blind20_record.py
在浏览器打开 http://127.0.0.1:3896 。回放后另行填写 references.tsv，再运行 scripts/eval_blind20.py。
不要使用原 36 题脚本的 --eval 或 --probe-wav 处理这批录音。
"""
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import phase26_human_corpus as recorder

CORPUS = recorder.CORPUS_DIR / "blind20"
# 每条只有交际意图。text 是界面提示，不能拿它当作用户实际说出的参考句。
TASKS = [
    ("ja_zh", "向店员说明商品哪里不合适，并说出你希望怎么处理。"),
    ("ja_zh", "朋友以为你已经同意了某项安排，澄清你其实没有答应。"),
    ("ja_zh", "请前台帮你处理一件忘在房间里的东西。"),
    ("ja_zh", "想订一个时段，说明日期、人数和你不能接受的时间。"),
    ("ja_zh", "给朋友描述一道你最近学做的菜，以及最难的一步。"),
    ("ja_zh", "你第一次来这座城市，向路人询问途中怎样换乘。"),
    ("ja_zh", "说说你为什么犹豫要不要接受一份邀请。"),
    ("ja_zh", "解释一次计划突然改变的原因和备选方案，试着自然夹两处中文。"),
    ("pure_ja", "跟朋友商量周日的见面地点和时间。"),
    ("pure_ja", "介绍一件每天都要做的家务。"),
    ("pure_ja", "在咖啡店为两个人点不同的饮品。"),
    ("pure_ja", "澄清昨天没有去过某个地方，并解释原因。"),
    ("pure_ja", "询问机场巴士的发车时间和票价。"),
    ("pure_ja", "描述一次手机或电脑出了故障的经历。"),
    ("en_zh", "告诉同事某件事为什么不能推迟到下周。"),
    ("en_zh", "给朋友推荐一部作品，说说它最打动你的地方。"),
    ("en_zh", "联系店铺时说明收到的数量与下单数量不同。"),
    ("en_zh", "谈谈最近养成的新习惯和遇到的困难，试着自然夹两处中文。"),
    ("pure_en", "向陌生人介绍一项你经常参加的活动。"),
    ("pure_en", "澄清一笔金额或一个日期，并解释误会从何而来。"),
]
GUIDE = {
    "ja_zh": "以日语为主，卡壳处自然夹中文。",
    "pure_ja": "全程用日语。",
    "en_zh": "以英语为主，卡壳处自然夹中文。",
    "pure_en": "全程用英语。",
}
PROMPTS = [
    dict(
        id=f"b{i:02d}",
        group=group,
        lang="ja" if group in ("ja_zh", "pure_ja") else "en",
        text=cue,
        kanaGuide=GUIDE[group],
    )
    for i, (group, cue) in enumerate(TASKS, 1)
]


def create_app():
    # 仅在当前独立录音进程中复用原脚本。原题库和录音文件保持不变。
    CORPUS.mkdir(parents=True, exist_ok=True)
    refs = CORPUS / "references.tsv"
    if not refs.exists():
        rows = ["id\tgroup\tlang\tspoken_with_zh_in_brackets\tmeaning"]
        rows += [f"{p['id']}\t{p['group']}\t{p['lang']}\t\t" for p in PROMPTS]
        refs.write_text("\n".join(rows) + "\n", encoding="utf-8")
    recorder.DEFAULT_PROMPTS = PROMPTS
    html = recorder.RECORDER_HTML
    if "EchoTalk · 20 条自然盲测 · 仅录音" not in html:
        intro = """<h2>EchoTalk · 20 条自然盲测 · 仅录音</h2>
    <p>按情境自由说一两句话，不用照读。按空格开始，再按一次保存。重录会覆盖当前盲测条目。</p>
    <p>录音只保存在本机 <code>local-engine/human_corpus/blind20/</code>。
    录完后回放，在同目录的 <code>references.tsv</code> 里填原话，用 [ ] 标出夹入的中文。请勿运行原 36 题评测。</p>"""
        html = html[: html.index("<h2>")] + intro + html[html.index('<div class="card">') :]
    recorder.RECORDER_HTML = html.replace("if (e.code === 'Space')", "if (e.code === 'Space' && !e.repeat)")
    return recorder.create_recorder_app(CORPUS)


if __name__ == "__main__":
    import uvicorn

    print("独立盲测仅录音，回放后另行标注。请打开 http://127.0.0.1:3896", flush=True)
    uvicorn.run(create_app(), host="127.0.0.1", port=3896, log_level="warning")
