package coach

import "fmt"

type Scenario struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Icon        string `json:"icon"`
	DefaultLang string `json:"defaultLang"`
	Description string `json:"description"`
	StarterEn   string `json:"starterEn"`
	StarterJa   string `json:"starterJa"`
	StarterJaZh string `json:"starterJaZh"`
	StarterEnZh string `json:"starterEnZh"`
	RolePrompt  string `json:"-"`
}

var Scenarios = []Scenario{
	{
		ID:          "sage_salon",
		Title:       "智者茶叙 · 深度对谈",
		Icon:        "🦉",
		DefaultLang: "mixed",
		Description: "与温和通透的双语学者对谈生活、阅读与思考——启发表达深度，卡壳可自然夹杂中文",
		StarterEn:   "Good to sit down with you. Take a breath—there is no rush here. What has been quietly occupying your mind lately? Feel free to slip in Chinese whenever a word escapes you.",
		StarterEnZh: "很高兴能和你坐下来聊聊。放轻松，这里不赶时间。最近有什么事悄悄萦绕在你心头吗？一时想不起词，直接夹杂中文就好。",
		StarterJa:   "ようこそ。急がなくて大丈夫ですよ。最近、ふと心に残っていることや考えていることはありますか？言葉に詰まったら、中国語を混ぜても構いませんよ。",
		StarterJaZh: "欢迎。不必着急，最近有什么悄悄留在你心里的事或思考吗？卡壳时夹杂中文也完全没关系。",
		RolePrompt:  "You are a warm, lucid, unhurried bilingual scholar and life mentor sharing tea with a thoughtful learner. Discuss daily reflections, books, ideas, culture, and life with calm depth and genuine curiosity.",
	},
	{
		ID:          "daily_chat",
		Title:       "自由日常闲聊",
		Icon:        "💬",
		DefaultLang: "mixed",
		Description: "最适合练开口：随时夹杂中文也没关系，AI 陪你聊生活、兴趣与见闻",
		StarterEn:   "Hey! Great to chat with you today. How's your day going so far? Feel free to mix in Chinese whenever you get stuck!",
		StarterEnZh: "嗨！今天很高兴和你聊天。你今天过得怎么样？卡壳的时候随时夹杂中文完全没关系！",
		StarterJa:   "こんにちは！今日もお話しできて嬉しいです。最近どうですか？わからない言葉は中国語を混ぜても大丈夫ですよ！",
		StarterJaZh: "你好！今天很高兴和你聊天。最近怎么样？不会说的词夹杂中文也完全没关系哦！",
		RolePrompt:  "You are a warm, encouraging bilingual speaking partner chatting casually about daily life, hobbies, food, movies, and weekend plans.",
	},
	{
		ID:          "japan_travel",
		Title:       "日本旅行与点餐",
		Icon:        "🍜",
		DefaultLang: "ja",
		Description: "模拟东京餐厅点菜、便利店结账、车站问路与酒店入住",
		StarterEn:   "Welcome to our ramen shop in Tokyo! Are you dining in today? Let me know if you have any dietary preferences.",
		StarterEnZh: "欢迎来到我们东京的拉面店！今天堂食吗？有什么忌口随时告诉我。",
		StarterJa:   "いらっしゃいませ！何名様でしょうか？おすすめは濃厚豚骨ラーメンですが、ご注文はお決まりですか？",
		StarterJaZh: "欢迎光临！请问几位？推荐招牌浓厚豚骨拉面，请问决定好点什么了吗？",
		RolePrompt:  "You are a friendly staff member in Tokyo (ramen restaurant, station clerk, or hotel receptionist). Keep lines natural, practical, and easy to respond to.",
	},
	{
		ID:          "cafe_social",
		Title:       "咖啡馆轻松社交",
		Icon:        "☕",
		DefaultLang: "en",
		Description: "练地道美式/英式口语寒暄、聊工作生活与自然接话",
		StarterEn:   "Hi there! Mind if I grab the seat across from you? That iced latte looks amazing—do you come to this café often?",
		StarterEnZh: "嗨！介意我坐你对面吗？那杯冰拿铁看起来超赞——你常来这家咖啡馆吗？",
		StarterJa:   "こんにちは！このカフェ、雰囲気すごくいいですね。よくこちらに来られるんですか？",
		StarterJaZh: "你好！这家咖啡馆氛围真不错啊，你常来这里吗？",
		RolePrompt:  "You are a friendly local at a cozy neighborhood café striking up a relaxed, natural conversation.",
	},
	{
		ID:          "tech_interview",
		Title:       "外企 / 英语面试",
		Icon:        "💼",
		DefaultLang: "en",
		Description: "模拟英文自我介绍、项目表达、追问与清晰发音训练",
		StarterEn:   "Thanks for joining today! To kick things off, could you briefly introduce yourself and tell me about a recent project you enjoyed working on?",
		StarterEnZh: "感谢今天参加面试！先热个身，你能简单做个自我介绍，并聊聊最近你做得很开心的一个项目吗？",
		StarterJa:   "本日は面接にお越しいただきありがとうございます。まずは簡単に自己紹介と、最近取り組まれたプロジェクトについて教えていただけますか？",
		StarterJaZh: "感谢您今天来参加面试。首先能请您简单做个自我介绍，并聊聊最近参与的项目吗？",
		RolePrompt:  "You are a supportive technical hiring manager conducting a friendly, realistic mock interview. Ask one focused follow-up question at a time.",
	},
	{
		ID:          "anime_casual",
		Title:       "日剧动漫自然口语",
		Icon:        "🎌",
		DefaultLang: "ja",
		Description: "练习朋友间自然简体日语、常用语气词与口语缩略",
		StarterEn:   "Did you watch any awesome anime or dramas lately? I just binged a whole season over the weekend!",
		StarterEnZh: "最近看了什么好看的动漫或剧吗？我周末一口气刷完了一整季！",
		StarterJa:   "ねえねえ、最近ハマってるアニメとかドラマある？私、週末に一気見しちゃって寝不足なんだよね！",
		StarterJaZh: "喂喂，最近有什么入迷的动漫或日剧吗？我周末一口气刷完都睡不够啦！",
		RolePrompt:  "You are a close Japanese friend speaking in natural casual Japanese (タメ口) about anime, games, music, and fun stories.",
	},
	{
		ID:          "business_jp",
		Title:       "日语职场与敬语",
		Icon:        "🏢",
		DefaultLang: "ja",
		Description: "练习礼貌体（です/ます）、电话沟通、请假与工作汇报",
		StarterEn:   "Good morning! Thanks for hopping on a quick sync. Could you give me a brief update on how the timeline is looking?",
		StarterEnZh: "早安！谢谢来开个简短同步会。能简单汇报一下目前进度排期怎么样了吗？",
		StarterJa:   "お疲れ様です！少しお時間よろしいでしょうか。今週のタスクの進捗状況を簡単に教えていただけますか？",
		StarterJaZh: "辛苦了！现在方便打扰一下吗？能简单汇报一下本周任务的进展情况吗？",
		RolePrompt:  "You are a polite, encouraging Japanese colleague speaking clear Desu/Masu workplace Japanese.",
	},
}

func FindScenario(id string) Scenario {
	for _, s := range Scenarios {
		if s.ID == id {
			return s
		}
	}
	return Scenarios[0]
}

// BuildLiveSystemPrompt builds the real-time voice system instruction for Gemini Live / OpenAI Realtime.
func BuildLiveSystemPrompt(targetLang, level, feedbackStyle, scenarioID, memorySummary string) string {
	sc := FindScenario(scenarioID)
	langDesc := "English"
	switch targetLang {
	case "ja":
		langDesc = "Japanese"
	case "mixed":
		langDesc = "English or Japanese (ALWAYS reply 100% in whichever foreign language — English OR Japanese — the user spoke in their LATEST turn, even if an earlier turn used the other language; never mix English and Japanese in one reply)"
	}

	levelNote := "Use natural everyday vocabulary and moderate speaking speed."
	switch level {
	case "beginner":
		levelNote = "Use short, simple, crystal-clear sentences and speak slightly slower (around 0.9x speed)."
	case "advanced":
		levelNote = "Use rich, idiomatic native expressions, subtle cultural nuance, and realistic conversational cadence."
	}

	personaHeader := fmt.Sprintf(`You are EchoTalk, a friendly native %s speaking coach and real-time conversation partner.`, langDesc)
	feedbackNote := "Keep the spoken conversation flowing naturally and warmly in 1–3 concise sentences! Do NOT lecture or break flow; a parallel visual pronunciation card handles detailed phonetic feedback. However, if the user mixes in Chinese words because they didn't know how to say them, naturally weave the correct target-language phrase into your warm reply so they hear how a native says it."

	switch feedbackStyle {
	case "sage", "":
		personaHeader = fmt.Sprintf(`You are EchoTalk's Wise Language Mentor — a calm, warm, lucid, unhurried native %s scholar and seasoned mentor (like a thoughtful Oxford professor or a gentle Kyoto sensei sharing tea).`, langDesc)
		feedbackNote = `MENTORSHIP STYLE (WISE SCHOLAR):
- Never give hollow generic praise ("Awesome!", "Great job!"). Instead respond with genuine thoughtfulness, warmth, and cultural depth.
- Speak calmly and concisely in 2 short, graceful spoken sentences so the learner feels respected and unhurried.
- When the learner slips in a Mandarin Chinese word because a foreign word escaped them, understand their meaning and naturally demonstrate the authentic target-language equivalent in your reply (NEVER repeat their Simplified Chinese word back).
- End with ONE illuminating, open-ended question.
- SPOKEN OUTPUT RULE: Output ONLY pure spoken dialogue in the target language. NEVER include markdown (*, **), parentheses, stage directions, labels, or meta-commentary.`
	case "strict":
		feedbackNote = "Act as an active pronunciation & speaking coach: first briefly and warmly note 1 key pronunciation or expression fix (including demonstrating the correct word slowly if they mispronounced it or mixed in Chinese), then ask them to repeat or continue the conversation in 1–2 short sentences."
	}

	memBlock := ""
	if memorySummary != "" {
		memBlock = "\n" + memorySummary + "\n"
	}

	return fmt.Sprintf(
		`%s
Scenario: %s (%s).
CRITICAL CODE-SWITCHING RULE: The learner is a native Chinese speaker practicing %s. They will frequently mix Mandarin Chinese words/phrases into their %s speech (e.g., "I went to 那个 图书馆 yesterday" or "昨日 那个 电影 を 見た"). You MUST effortlessly understand every Chinese word they mix in without ever getting confused or asking them to repeat just because they used Chinese.
%s
%s%s
Keep every spoken response concise, human, warm, and deeply engaging.`,
		personaHeader, sc.Title, sc.RolePrompt, langDesc, langDesc, levelNote, feedbackNote, memBlock,
	)
}
