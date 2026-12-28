# EchoTalk（回声语伴）— 智者导师级实时英日口语对话与深度纠音教练

面向英语与日语学习者的跨平台本地口语学习软件，支持 **中英 / 中日混说无缝理解、Gemini Live / OpenAI Realtime 全双工实时语音、智者导师级深度剖析（中式思维拆解 + 双档表达 + 语气微差）、原声 vs 标准音连播对比、Live 自动译文与日语振假名、气泡点词即查、整场智者复盘与跨会话长期记忆**。

## 核心特性

- **🦉 温和通透的「智者导师」对谈**
  - 内置 **「智者茶叙 · 深度对谈」**、日本旅行、咖啡馆社交、英语面试、日剧口语、日语职场 6+1 场景。
  - 随时夹杂中文无障碍（如 *"Yesterday I went to 那个 图书馆"* 或 *"昨日 那个 拉面店 に行って 很好吃"*），导师自然听懂并在回应中顺滑带出地道母语说法。
- **⚡ 全双工实时语音（Live）+ 近场防串音**
  - 接入 **Gemini Live API**（支持 `gemini-4-live` / `gemini-3.8-live` / `gemini-3.1-flash-live-preview`，使用新版 `realtimeInput.audio` + `audioStreamEnd` 协议）与 **OpenAI Realtime API**。
  - 关闭浏览器 AGC 自动增益 + 实时噪音门限滑块 + **「Live 按住空格 / 按住按钮说话」** 强防串音模式，周围有人聊天也不串音，且大幅节省 Live 音频 Token。
- **🔍 右侧「智者深度剖析」与真实波形听音纠音**
  - **首要突破口 + 一条智者心法**：先拎出改掉收益最大的 1 个核心问题，拒绝碎片化说教。
  - **双档表达精修**：同时提供 **日常地道版** 与 **优雅进阶版（母语高手）**，附 **语气微差（Nuance）** 与 **中式思维 → 母语思维拆解**。
  - **原声 vs 示范一键连播对比**：连续播放你的原声 → 0.4s 停顿 → 母语标准示范，附 0.75x 慢读与专项跟读挑战。
  - **逐词发音诊断**：英语 IPA / 重音 / 弱读连读；日语长短音 / 促音 / 清浊音 / 高低音调。
- **✨ Live 自动译文 + 日语 `<ruby>` 振假名 + 点词即查**
  - Live 对话结束后自动异步补出中文译文与日语汉字平假名注音。
  - 点击任意对话气泡里的英文/日文词，即刻弹出智者词卡（音标/假名 + 语境微注 + 发音要领 + 一键收词）。
- **📜 修行档案 & 🧠 跨会话导师长期记忆**
  - 一键生成整场 **「智者深度复盘」**（智者寄语、思维惯性、发音根源突破点、经典句精修、下次微练习任务），本地持久化存档并支持导出 Markdown。
  - 自动提炼最近 2 次复盘中的高频薄弱项注入下次对谈，越聊越懂你。
- **双语生词本 & 自动系统代理**
  - 支持英/日双语生词本、跟读复习、CSV / Markdown / JSON 导出。
  - macOS 自动读取 `scutil --proxy`，Windows 自动读取注册表系统代理。

- **🛡 纯离线 Apple Silicon (M5) 引擎 + 严格离线策略（OfflineStrict）**
  - 一键切换 **「🛡 纯离线本地」** 与 **「☁️ 云端 Gemini」**，生词本、修行档案与导师长期记忆完全互通。
  - 开启 `OfflineStrict` 后从 Go 网关与前端双层锁死，零外网请求、零云端回退；本地通过 `mlx-whisper` + `Qwen3-4B/8B-4bit`（4K 上下文预算 + 动态分句 + 随时打断）+ `Kokoro-82M` 实现 0 Token 准实时语音对谈。
- **📈 诚实证据等级（L0–L4）+ 双轨无损测量 + Praat $F_0$ 半音曲线**
  - 严格区分 L0（文本）/ L1（转写）/ L2（多模态听感）/ L3（Praat 声学实测）/ L4（跨会话证实），**无真实音频绝不伪造分数**。
  - AudioWorklet 抗混叠低通重采样 + **通话轨 / 原始测量轨分离**，避免增益限幅破坏摩擦音与音长。
  - 内置 **「🎯 声学微练道场」**：英语最小对立对 5 步「先盲听后开口」+ 日语长短音 / 促音 / 「词+助词」东京式音调核，实时绘制用户原声 vs 母语示范的双轨相对半音 $F_0$ 曲线与时长比。
- **🔁 主动重述（Reformulation）+ 延迟复现（Spaced Retrieval）+ 结构化学习档案**
  - 对话中用中文搭桥卡壳后，支持一键「脱掉中文主动重述」，并写入英日分轨结构化档案；后续对话中自然创设语境并在你自主说出后自动晋升掌握状态。

## 快速启动

### macOS（含本地 MLX 离线引擎自动拉起）
```bash
./scripts/run-mac.sh
```
如需首次安装本地纯离线 M5 MLX + Praat 引擎依赖：
```bash
./scripts/start-local-engine.sh
```
启动后浏览器自动打开 `http://127.0.0.1:3890/`，可点击顶部 **「☁️ 云端模式 / 🛡 纯离线本地」** 一键切换。

> 省 Token 推荐组合：Live 选 `gemini-3.8-live`（或 `gemini-3.1-flash-live-preview`），纠音分析选 `gemini-3.8-flash`（或 `gemini-3.5-flash-lite`），并开启「按住空格说话」。

### 本地测试与跨平台编译
```bash
# 运行单元测试
go test -v -count=1 ./...

# 编译 macOS 二进制
go build -o dist/echotalk ./cmd/echotalk

# 交叉编译 Windows x64 程序
CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -o dist/EchoTalk.exe ./cmd/echotalk
```

## 项目结构
```text
cmd/echotalk/          # 本地服务入口与跨平台启动器
internal/coach/        # 智者多模态听音纠音、整场复盘、气泡注音、点词查词与播音 TTS
internal/live/         # Gemini Live / OpenAI Realtime 全双工 WebSocket 中继代理
internal/reflection/   # 修行档案本地持久化与跨会话导师长期记忆提炼
internal/vocab/        # 英日双语生词本存储与 CSV/MD/JSON 导出
internal/config/       # 本地配置持久化（保存在系统 Application Support 目录，绝不进 Git）
internal/platform/     # macOS / Windows 系统代理自动检测
internal/server/       # HTTP/WS 路由与嵌入前端 UI（AudioWorklet、近场防串音、智者剖析界面）
```
