package coach

// DrillPair represents a focused ear-before-mouth acoustic drill item
// (English Minimal Pairs or Japanese P0 Mora / Long-Vowel / Sokuon / Word+Particle Pitch Accent).
type DrillOption struct {
	Word      string `json:"word"`
	WithPart  string `json:"withParticle,omitempty"` // e.g. はしが (for JP pitch accent!)
	Reading   string `json:"reading"`
	PitchMark string `json:"pitchMark,omitempty"` // e.g. は↘しが ① vs は↗し↘が ②
	IPA       string `json:"ipa,omitempty"`
	Meaning   string `json:"meaning"`
	Sentence  string `json:"sentence"`
	SentenceZh string `json:"sentenceZh"`
}

type AcousticDrill struct {
	ID          string        `json:"id"`
	Lang        string        `json:"lang"`     // en | ja
	Category    string        `json:"category"` // minimal_pair | word_stress | jp_long_vowel | jp_sokuon | jp_pitch
	Title       string        `json:"title"`
	SkillKey    string        `json:"skillKey"` // linked directly to profile.PronunciationSkill!
	FocusTip    string        `json:"focusTip"`
	Options     []DrillOption `json:"options"`
}

var AcousticDrills = []AcousticDrill{
	// ---------- English P0 Minimal Pairs & Word Stress ----------
	{
		ID:       "en_th_s",
		Lang:     "en",
		Category: "minimal_pair",
		Title:    "咬舌 /θ/ vs 平舌 /s/（think / sink）",
		SkillKey: "英语咬舌音 /θ/ vs /s/",
		FocusTip: "发 /θ/ 时舌尖必须轻轻伸出并触碰上齿缘再吹气；如果舌尖躲在齿后，就会变成 /s/。",
		Options: []DrillOption{
			{Word: "think", IPA: "/θɪŋk/", Meaning: "思考、认为", Sentence: "I think this idea works.", SentenceZh: "我觉得这个主意可行。"},
			{Word: "sink", IPA: "/sɪŋk/", Meaning: "下沉、水槽", Sentence: "The boat began to sink.", SentenceZh: "那艘船开始下沉了。"},
		},
	},
	{
		ID:       "en_r_l",
		Lang:     "en",
		Category: "minimal_pair",
		Title:    "卷舌 /r/ vs 边音 /l/（right / light）",
		SkillKey: "英语 /r/ 与 /l/ 对立",
		FocusTip: "发 /l/ 时舌尖顶住上齿龈；发 /r/ 时舌尖微卷悬空绝不碰上颚，同时双唇微撮。",
		Options: []DrillOption{
			{Word: "right", IPA: "/raɪt/", Meaning: "正确的、右边", Sentence: "Turn right at the corner.", SentenceZh: "在拐角处右转。"},
			{Word: "light", IPA: "/laɪt/", Meaning: "光线、轻的", Sentence: "The morning light feels warm.", SentenceZh: "清晨的阳光很温暖。"},
		},
	},
	{
		ID:       "en_short_long_i",
		Lang:     "en",
		Category: "minimal_pair",
		Title:    "松元音 /ɪ/ vs 紧元音 /iː/（ship / sheep）",
		SkillKey: "英语松紧元音 /ɪ/ vs /iː/",
		FocusTip: "重点不只是长短！/iː/ 嘴角用力向两侧拉开像微笑；/ɪ/ 嘴唇放松、下巴微落、声音短促靠后。",
		Options: []DrillOption{
			{Word: "ship", IPA: "/ʃɪp/", Meaning: "轮船", Sentence: "The ship is leaving tonight.", SentenceZh: "轮船今晚启航。"},
			{Word: "sheep", IPA: "/ʃiːp/", Meaning: "绵羊", Sentence: "The sheep is sleeping quietly.", SentenceZh: "绵羊正在安静地睡觉。"},
		},
	},
	{
		ID:       "en_ae_e",
		Lang:     "en",
		Category: "minimal_pair",
		Title:    "大口 /æ/ vs 半开 /ɛ/（bad / bed）",
		SkillKey: "英语元音 /æ/ vs /ɛ/",
		FocusTip: "发 /æ/ 时下巴明显向下打开（约能竖放两指），舌前部压低；发 /ɛ/ 只需自然微张。",
		Options: []DrillOption{
			{Word: "bad", IPA: "/bæd/", Meaning: "糟糕的", Sentence: "That was a bad habit.", SentenceZh: "那曾是个坏习惯。"},
			{Word: "bed", IPA: "/bɛd/", Meaning: "床", Sentence: "I went to bed early.", SentenceZh: "我昨晚很早就睡了。"},
		},
	},
	{
		ID:       "en_stress_photo",
		Lang:     "en",
		Category: "word_stress",
		Title:    "英语重音移位（PHOtograph / phoTOGraphy）",
		SkillKey: "英语多音节词重音节奏",
		FocusTip: "重音不只是变高，更是「拉长 + 音量饱满 + 元音清晰」，非重音音节要轻柔弱化为 /ə/。",
		Options: []DrillOption{
			{Word: "photograph", IPA: "/ˈfoʊ.tə.ɡræf/", Meaning: "照片（重音在第 1 音节）", Sentence: "She took a clear photograph.", SentenceZh: "她拍了一张清晰的照片。"},
			{Word: "photography", IPA: "/fəˈtɑː.ɡrə.fi/", Meaning: "摄影术（重音在第 2 音节）", Sentence: "He fell in love with photography.", SentenceZh: "他爱上了摄影。"},
		},
	},

	// ---------- Japanese P0 Prosody Drills (Long Vowel, Sokuon, Word+Particle Pitch) ----------
	{
		ID:       "ja_long_obasan",
		Lang:     "ja",
		Category: "jp_long_vowel",
		Title:    "日语长短音拍长（おばさん / おばあさん）",
		SkillKey: "日语长音拍长",
		FocusTip: "日语每个假名占等长 1 拍！おばあさん 的 あ 必须稳稳拉足两拍，不要急着滑过去。",
		Options: []DrillOption{
			{Word: "おばさん", Reading: "おばさん", PitchMark: "お↗ばさん ⓪（4拍）", Meaning: "阿姨", Sentence: "となりの おばさんが やさしいです。", SentenceZh: "隔壁阿姨很亲切。"},
			{Word: "おばあさん", Reading: "おばあさん", PitchMark: "お↗ばあ↘さん ②（5拍）", Meaning: "老奶奶", Sentence: "おばあさんが お茶を いれました。", SentenceZh: "老奶奶泡了茶。"},
		},
	},
	{
		ID:       "ja_long_biru",
		Lang:     "ja",
		Category: "jp_long_vowel",
		Title:    "外来语长音（ビル / ビール）",
		SkillKey: "日语长音拍长",
		FocusTip: "观察下方时长对比：ビール 比 ビル 明显多出 1 个完整节拍，且在 ビ 后立刻降调。",
		Options: []DrillOption{
			{Word: "ビル", Reading: "びる", PitchMark: "ビ↘ル ①（2拍）", Meaning: "大楼", Sentence: "高いビルが見えます。", SentenceZh: "能看到高楼。"},
			{Word: "ビール", Reading: "びーる", PitchMark: "ビ↘ール ①（3拍）", Meaning: "啤酒", Sentence: "冷たいビールをください。", SentenceZh: "请给我一杯冰啤酒。"},
		},
	},
	{
		ID:       "ja_sokuon_kite",
		Lang:     "ja",
		Category: "jp_sokuon",
		Title:    "日语促音停顿（きて / きって）",
		SkillKey: "日语促音 っ 拍长",
		FocusTip: "发 きって 时，发完 き 舌尖先抵住 t 位置憋住一整拍气，再爆破出 て！绝不是随便读快。",
		Options: []DrillOption{
			{Word: "きて", Reading: "きて", PitchMark: "き↘て（2拍）", Meaning: "请过来（来て）", Sentence: "こちらへ 来てください。", SentenceZh: "请到这边来。"},
			{Word: "きって", Reading: "きって", PitchMark: "き↗って ⓪（3拍）", Meaning: "邮票（切手）", Sentence: "切手を 二枚 ください。", SentenceZh: "请给我两张邮票。"},
		},
	},
	{
		ID:       "ja_pitch_hashi",
		Lang:     "ja",
		Category: "jp_pitch",
		Title:    "东京式音调核 + 助词が（箸 / 橋 / 端）",
		SkillKey: "日语词+助词音调核",
		FocusTip: "孤立读「はし」很难听出尾高与平板的差别！必须带上助词「が」：筷子第1拍就降，桥在し后降，边缘一直平。",
		Options: []DrillOption{
			{Word: "箸が", WithPart: "はしが", Reading: "はしが", PitchMark: "は↘しが ①（头高·筷子）", Meaning: "筷子", Sentence: "箸が テーブルに あります。", SentenceZh: "桌上有筷子。"},
			{Word: "橋が", WithPart: "はしが", Reading: "はしが", PitchMark: "は↗し↘が ②（尾高·桥）", Meaning: "桥", Sentence: "長い 橋が 見えます。", SentenceZh: "能看到一座长桥。"},
			{Word: "端が", WithPart: "はしが", Reading: "はしが", PitchMark: "は↗しが ⓪（平板·边缘）", Meaning: "边缘", Sentence: "道の 端が せまいです。", SentenceZh: "路边很窄。"},
		},
	},
	{
		ID:       "ja_pitch_ame",
		Lang:     "ja",
		Category: "jp_pitch",
		Title:    "头高① vs 平板⓪ + 助词が（雨が / 飴が）",
		SkillKey: "日语词+助词音调核",
		FocusTip: "对比下方半音 F0 曲线：「雨が」是一高二低往下掉，「飴が」是一低二高平稳延续到助词。",
		Options: []DrillOption{
			{Word: "雨が", WithPart: "あめが", Reading: "あめが", PitchMark: "あ↘めが ①（头高·雨）", Meaning: "雨", Sentence: "静かな 雨が 降っています。", SentenceZh: "正下着安静的雨。"},
			{Word: "飴が", WithPart: "あめが", Reading: "あめが", PitchMark: "あ↗めが ⓪（平板·糖果）", Meaning: "糖果", Sentence: "甘い 飴が 好きです。", SentenceZh: "喜欢甜甜的糖果。"},
		},
	},
}
