package coach

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"echotalk/internal/config"
	"echotalk/internal/reflection"
)

type ReflectionTurn struct {
	Role            string               `json:"role"`
	Text            string               `json:"text"`
	Score           int                  `json:"score,omitempty"`
	EvidenceLevel   string               `json:"evidenceLevel,omitempty"`
	Issues          []PronunciationIssue `json:"issues,omitempty"`
	CodeSwitchFixes []CodeSwitchFix      `json:"codeSwitchFixes,omitempty"`
	NaturalRewrite  string               `json:"naturalRewrite,omitempty"`
}

type ReflectionRequest struct {
	TargetLang string           `json:"targetLang"`
	Level      string           `json:"level"`
	ScenarioID string           `json:"scenarioId"`
	Turns      []ReflectionTurn `json:"turns"`
}

type RubySegment struct {
	Text string `json:"text"`
	Rt   string `json:"rt"` // Hiragana reading for kanji segments; empty for kana/punctuation
}

type AnnotateRequest struct {
	Text string `json:"text"`
	Lang string `json:"lang"` // en | ja | mixed
}

type AnnotateResponse struct {
	Lang         string        `json:"lang"`
	Zh           string        `json:"zh"`
	Reading      string        `json:"reading"`
	Romaji       string        `json:"romaji"`
	RubySegments []RubySegment `json:"rubySegments"`
}

type WordLookupRequest struct {
	Word    string `json:"word"`
	Context string `json:"context"`
	Lang    string `json:"lang"`
}

type WordLookupResponse struct {
	Word             string `json:"word"`
	Lang             string `json:"lang"`
	Reading          string `json:"reading"`
	Phonetic         string `json:"phonetic"`
	Pos              string `json:"pos"`
	Meaning          string `json:"meaning"`
	ContextNuance    string `json:"contextNuance"`
	PronunciationTip string `json:"pronunciationTip"`
	Example          string `json:"example"`
	ExampleZh        string `json:"exampleZh"`
}

// callGeminiTextJSON invokes Gemini generateContent expecting JSON and automatically falls back
// if a lightweight fast model isn't enabled on the user's account.
func (a *Analyzer) callGeminiTextJSON(ctx context.Context, cfg config.Settings, preferredModels []string, prompt string, temp float64, out any) (string, error) {
	seen := map[string]bool{}
	var models []string
	for _, m := range preferredModels {
		m = strings.TrimSpace(m)
		if m != "" && !seen[m] {
			seen[m] = true
			models = append(models, m)
		}
	}
	if cm := strings.TrimSpace(cfg.Gemini.CoachModel); cm != "" && !seen[cm] {
		models = append(models, cm)
	}
	if len(models) == 0 {
		models = []string{"gemini-3.8-flash"}
	}

	var lastErr error
	for _, model := range models {
		endpoint := fmt.Sprintf(
			"https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s",
			url.PathEscape(model),
			url.QueryEscape(strings.TrimSpace(cfg.Gemini.APIKey)),
		)
		genCfg := map[string]any{
			"temperature":      temp,
			"responseMimeType": "application/json",
		}
		low := strings.ToLower(model)
		if strings.Contains(low, "gemini-4") || strings.Contains(low, "gemini-3") {
			genCfg["thinkingConfig"] = map[string]any{"thinkingLevel": "low"}
		}
		payload := map[string]any{
			"contents":         []map[string]any{{"role": "user", "parts": []map[string]string{{"text": prompt}}}},
			"generationConfig": genCfg,
		}
		var resp struct {
			Candidates []struct {
				Content struct {
					Parts []struct {
						Text string `json:"text"`
					} `json:"parts"`
				} `json:"content"`
			} `json:"candidates"`
		}
		err := a.doJSON(ctx, http.MethodPost, endpoint, map[string]string{"Content-Type": "application/json"}, payload, &resp)
		if err != nil && strings.Contains(err.Error(), "HTTP 400") && genCfg["thinkingConfig"] != nil {
			delete(genCfg, "thinkingConfig")
			err = a.doJSON(ctx, http.MethodPost, endpoint, map[string]string{"Content-Type": "application/json"}, payload, &resp)
		}
		if err != nil {
			lastErr = err
			continue
		}
		if len(resp.Candidates) == 0 {
			lastErr = errors.New("Gemini 返回为空")
			continue
		}
		var sb strings.Builder
		for _, p := range resp.Candidates[0].Content.Parts {
			sb.WriteString(p.Text)
		}
		if err := json.Unmarshal(extractJSONObject(sb.String()), out); err != nil {
			lastErr = fmt.Errorf("JSON 解析失败: %w", err)
			continue
		}
		return "gemini:" + model, nil
	}
	return "", lastErr
}

func (a *Analyzer) callOpenAICompatJSON(ctx context.Context, base, apiKey, model, sysMsg, prompt string, temp float64, out any) error {
	payload := map[string]any{
		"model":           model,
		"temperature":     temp,
		"response_format": map[string]string{"type": "json_object"},
		"messages": []map[string]string{
			{"role": "system", "content": sysMsg},
			{"role": "user", "content": prompt},
		},
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	headers := map[string]string{
		"Content-Type":  "application/json",
		"Authorization": "Bearer " + strings.TrimSpace(apiKey),
	}
	if err := a.doJSON(ctx, http.MethodPost, strings.TrimRight(base, "/")+"/chat/completions", headers, payload, &resp); err != nil {
		return err
	}
	if len(resp.Choices) == 0 {
		return errors.New("AI 未返回有效内容")
	}
	return json.Unmarshal(extractJSONObject(resp.Choices[0].Message.Content), out)
}

// GenerateReflection synthesizes the entire conversation into a deep Wise-Mentor session reflection.
func (a *Analyzer) GenerateReflection(ctx context.Context, req ReflectionRequest, cfg config.Settings) (reflection.Record, error) {
	sc := FindScenario(req.ScenarioID)
	userTurns := 0
	scoreSum, scoreCount := 0, 0
	verifiedAudioTurns := 0
	lowScoreAudioTurns := 0
	var verifiedIssueAnchors []string
	addAnchor := func(s string) {
		v := strings.ToLower(strings.TrimSpace(s))
		if len([]rune(v)) >= 2 {
			verifiedIssueAnchors = append(verifiedIssueAnchors, v)
		}
	}
	var transcriptBuf strings.Builder
	for _, t := range req.Turns {
		role := "Learner"
		if t.Role == "ai" || t.Role == "assistant" {
			role = "Mentor"
		}
		evTag := t.EvidenceLevel
		if evTag == "" {
			if t.Score > 0 {
				evTag = "L2"
			} else {
				evTag = "L0"
			}
		}
		turnVerified := evTag == "L2" || evTag == "L3" || evTag == "L4"
		if role == "Learner" {
			userTurns++
			if turnVerified {
				verifiedAudioTurns++
				if t.Score > 0 {
					scoreSum += t.Score
					scoreCount++
					if t.Score < 85 {
						lowScoreAudioTurns++
					}
				}
				transcriptBuf.WriteString(fmt.Sprintf("%s [%s VERIFIED AUDIO]: %s\n", role, evTag, strings.TrimSpace(t.Text)))
			} else {
				transcriptBuf.WriteString(fmt.Sprintf("%s [%s TEXT/ASR ONLY - DO NOT CRITIQUE PRONUNCIATION OF THIS TURN]: %s\n", role, evTag, strings.TrimSpace(t.Text)))
			}
		} else {
			transcriptBuf.WriteString(fmt.Sprintf("%s: %s\n", role, strings.TrimSpace(t.Text)))
		}
		if turnVerified && t.Score > 0 {
			transcriptBuf.WriteString(fmt.Sprintf("  [pronunciationScore=%d]\n", t.Score))
		}
		// STRICT PROVENANCE: An issue qualifies as verifiedAudioIssue ONLY when BOTH its turn has verified audio AND the issue itself isn't L0/L1!
		if turnVerified {
			for _, iss := range t.Issues {
				if iss.EvidenceLevel == "" || iss.EvidenceLevel == "L2" || iss.EvidenceLevel == "L3" || iss.EvidenceLevel == "L4" {
					transcriptBuf.WriteString(fmt.Sprintf("  [verifiedAudioIssue: %s (%s) -> %s]\n", iss.Word, iss.IssueType, iss.Tip))
					addAnchor(iss.Word)
					addAnchor(iss.IssueType)
				}
			}
		}
		for _, cs := range t.CodeSwitchFixes {
			transcriptBuf.WriteString(fmt.Sprintf("  [codeSwitch: %s -> %s]\n", cs.Chinese, cs.Target))
		}
	}
	if userTurns == 0 {
		return reflection.Record{}, errors.New("请先至少说 1 句话，再让智者为你生成本轮深度复盘")
	}
	// Honest average: 0 means no verified acoustic scores in this session (NEVER fake 82!)
	avgScore := 0
	if scoreCount > 0 {
		avgScore = scoreSum / scoreCount
	}

	scoreDesc := "未进行百分制听音打分（严禁将未评测说成 0 分！）"
	if scoreCount > 0 {
		scoreDesc = fmt.Sprintf("平均听感参考 %d 分", avgScore)
	}
	pronRule := ""
	if verifiedAudioTurns == 0 {
		pronRule = "\nSTRICT EVIDENCE RULE: There is ZERO verified acoustic/audio evidence in this session. You MUST return \"pronunciationRoots\": [] (empty array) and NEVER invent pronunciation flaws or describe unmeasured speech as 0 points!"
	}

	prompt := fmt.Sprintf(`You are EchoTalk's Wise Language Mentor — a warm, lucid, deeply perceptive English & Japanese scholar reviewing a complete conversation session with your Chinese-speaking student.
Scenario: %s. Target language: %s. Learner level: %s. User turns: %d. Acoustic status: %s.%s

Session log:
%s

Distill this session like a master mentor writing a memorable, calm, deeply insightful review letter in Chinese (warm, honest, zero empty flattery, focused on root causes rather than trivia).
Return STRICTLY valid JSON:
{
  "title": "a graceful, concrete Chinese title summarizing today's session theme (<= 16 chars)",
  "sageLetter": "3-4 warm, lucid Chinese sentences speaking directly to the learner as a wise mentor: acknowledge genuine growth, name the core bottleneck with kindness, and give clarity",
  "strengths": ["2-3 specific things the learner genuinely did well in Chinese"],
  "thinkingPatterns": ["1-3 root Chinese-to-target phrasing/thinking habits noticed across this session (concise Chinese, actionable)"],
  "pronunciationRoots": ["1-2 highest-leverage root pronunciation habits to fix first (concise Chinese, e.g. 英语重音节拍/日语长音拖拍)"],
  "codeSwitchTop": [
    {"chinese": "Chinese word/phrase the learner reached for", "target": "idiomatic target expression", "reading": "IPA or Kana", "explanation": "brief Chinese nuance"}
  ],
  "keyUpgrades": [
    {"original": "learner's actual utterance", "natural": "everyday native phrasing", "elevated": "refined eloquent phrasing", "reading": "Kana if Japanese else empty", "why": "concise Chinese explanation of the shift"}
  ],
  "nextPracticeGoal": "ONE clear, memorable micro-practice intention for the next conversation (<= 55 Chinese chars)",
  "vocabSuggestions": [
    {"word": "high-value word/phrase from this session", "lang": "en or ja", "reading": "Kana if ja else empty", "phonetic": "IPA or Romaji", "translation": "concise Chinese meaning", "tip": "usage/pronunciation insight"}
  ]
}`, sc.Title, req.TargetLang, req.Level, userTurns, scoreDesc, pronRule, transcriptBuf.String())

	var rec reflection.Record
	provider := a.resolveProvider(cfg)
	var err error
	var engine string

	switch provider {
	case "local":
		engine, err = a.callLocalChatJSON(ctx, cfg.Local, "reflection", "You are EchoTalk's Wise Language Mentor. Return strictly valid JSON.", prompt, 0.35, 1200, &rec)
	case "gemini":
		engine, err = a.callGeminiTextJSON(ctx, cfg, []string{cfg.Gemini.CoachModel, "gemini-3.8-flash", "gemini-3.5-flash-lite"}, prompt, 0.35, &rec)
	case "openai":
		model := cfg.OpenAI.CoachModel
		if model == "" {
			model = "gpt-4o-mini"
		}
		base := cfg.OpenAI.BaseURL
		if base == "" {
			base = "https://api.openai.com/v1"
		}
		err = a.callOpenAICompatJSON(ctx, base, cfg.OpenAI.APIKey, model, "You are a wise bilingual mentor. Return strictly valid JSON.", prompt, 0.35, &rec)
		engine = "openai:" + model
	case "deepseek":
		model := cfg.DeepSeek.Model
		if model == "" {
			model = "deepseek-chat"
		}
		base := cfg.DeepSeek.BaseURL
		if base == "" {
			base = "https://api.deepseek.com/v1"
		}
		err = a.callOpenAICompatJSON(ctx, base, cfg.DeepSeek.APIKey, model, "You are a wise bilingual mentor. Return strictly valid JSON.", prompt, 0.35, &rec)
		engine = "deepseek:" + model
	default:
		// Strict honesty: in free L0 mode, NEVER fabricate pronunciation roots that would pollute long-term memory!
		rec = reflection.Record{
			Title:              sc.Title + " · 对话小结",
			SageLetter:         "你已经勇敢迈出了用外语表达想法的一步。本次在免费体验模式（L0）下仅记录文本对话，未做真实声学评测。开启「🛡 纯离线本地引擎」或配置 Gemini Key 后，智者导师将结合真实语音与历史档案给出深度复盘。",
			Strengths:          []string{"敢于在真实语境中持续输出", "遇到卡壳词能用中文衔接保持对话不断裂"},
			ThinkingPatterns:   []string{},
			PronunciationRoots: []string{},
			NextPracticeGoal:   "下次对话时，挑 1 句之前夹杂中文的句子，试着全程用目标语主动重述一遍。",
		}
		engine = "free-demo"
	}
	if err != nil {
		return reflection.Record{}, fmt.Errorf("生成智者复盘失败: %w", err)
	}

	rec.TargetLang = req.TargetLang
	rec.ScenarioID = sc.ID
	rec.ScenarioTitle = sc.Title
	rec.TurnCount = userTurns
	rec.AvgScore = avgScore
	rec.EngineUsed = engine
	if verifiedAudioTurns == 0 || (len(verifiedIssueAnchors) == 0 && lowScoreAudioTurns == 0) {
		// Hard provenance guard: NEVER emit pronunciation roots when verified audio turns had zero pronunciation issues!
		rec.PronunciationRoots = []string{}
	} else if len(verifiedIssueAnchors) > 0 {
		var grounded []string
		for _, root := range rec.PronunciationRoots {
			low := strings.ToLower(root)
			for _, anc := range verifiedIssueAnchors {
				if strings.Contains(low, anc) {
					grounded = append(grounded, root)
					break
				}
			}
		}
		rec.PronunciationRoots = grounded
	}
	if strings.TrimSpace(rec.Title) == "" {
		rec.Title = sc.Title + " · 智者复盘"
	}
	return rec, nil
}

// AnnotateMessage enriches a Live AI reply with natural Chinese translation and (for Japanese) Ruby furigana segments.
func (a *Analyzer) AnnotateMessage(ctx context.Context, req AnnotateRequest, cfg config.Settings) (AnnotateResponse, error) {
	text := strings.TrimSpace(req.Text)
	if text == "" {
		return AnnotateResponse{}, errors.New("空文本")
	}
	lang := defaultLang(req.Lang)
	if hasKana(text) {
		lang = "ja"
	} else if req.Lang == "mixed" {
		lang = "en"
	}

	provider := a.resolveProvider(cfg)
	if provider == "local" {
		prompt := fmt.Sprintf(`Annotate this %s sentence for a Chinese learner:
%q
Return STRICTLY valid JSON:
{"lang":"%s","zh":"natural Chinese translation","reading":"if Japanese, full Hiragana reading else empty","romaji":"if Japanese, romaji else empty","rubySegments":[{"text":"surface token","rt":"Hiragana ONLY for kanji else empty"}]}
If lang is "en", rubySegments must be [].`, lang, text, lang)
		var out AnnotateResponse
		if _, err := a.callLocalChatJSON(ctx, cfg.Local, "annotate", "Return strictly valid JSON.", prompt, 0.1, 600, &out); err != nil {
			return AnnotateResponse{}, err
		}
		if out.Lang == "" {
			out.Lang = lang
		}
		return out, nil
	}
	if provider == "gemini" {
		prompt := fmt.Sprintf(`Annotate this %s sentence for a Chinese learner:
%q
Return STRICTLY valid JSON:
{
  "lang": "%s",
  "zh": "natural, graceful Chinese translation",
  "reading": "if Japanese, full Hiragana reading; else empty string",
  "romaji": "if Japanese, Hepburn romaji; else empty string",
  "rubySegments": [
    {"text": "surface token", "rt": "Hiragana reading ONLY if text contains Kanji, else empty string"}
  ]
}
Rule: If lang is "en", leave reading, romaji as "" and rubySegments as []. If lang is "ja", rubySegments concatenated MUST equal the exact original sentence with every Kanji word carrying its exact Hiragana rt.`, lang, text, lang)

		var out AnnotateResponse
		// Prefer ultra-fast zero-thinking Flash-Lite for cheap, instant bubble enrichment!
		if _, err := a.callGeminiTextJSON(ctx, cfg, []string{"gemini-3.5-flash-lite", "gemini-3.8-flash", cfg.Gemini.CoachModel}, prompt, 0.1, &out); err == nil && out.Zh != "" {
			if out.Lang == "" {
				out.Lang = lang
			}
			return out, nil
		}
	} else if provider == "openai" || provider == "deepseek" {
		base, key, model := cfg.OpenAI.BaseURL, cfg.OpenAI.APIKey, cfg.OpenAI.CoachModel
		if provider == "deepseek" {
			base, key, model = cfg.DeepSeek.BaseURL, cfg.DeepSeek.APIKey, cfg.DeepSeek.Model
		}
		if base == "" {
			if provider == "deepseek" {
				base = "https://api.deepseek.com/v1"
			} else {
				base = "https://api.openai.com/v1"
			}
		}
		if model == "" {
			if provider == "deepseek" {
				model = "deepseek-chat"
			} else {
				model = "gpt-4o-mini"
			}
		}
		prompt := fmt.Sprintf(`Translate %q (%s) into natural Chinese. If Japanese, also provide reading (Hiragana), romaji, and rubySegments [{"text":"...","rt":"..."}]. Return JSON {"lang":"%s","zh":"...","reading":"...","romaji":"...","rubySegments":[]}.`, text, lang, lang)
		var out AnnotateResponse
		if err := a.callOpenAICompatJSON(ctx, base, key, model, "Return strictly valid JSON.", prompt, 0.1, &out); err == nil && out.Zh != "" {
			if out.Lang == "" {
				out.Lang = lang
			}
			return out, nil
		}
	}

	// Fast free translation fallback
	zh, romaji, err := a.freeTranslate(ctx, text, lang, "zh-CN")
	if err != nil {
		return AnnotateResponse{}, err
	}
	return AnnotateResponse{
		Lang:   lang,
		Zh:     zh,
		Romaji: romaji,
	}, nil
}

// LookupWord provides instant contextual dictionary + Sage nuance + pronunciation guidance for any clicked word.
func (a *Analyzer) LookupWord(ctx context.Context, req WordLookupRequest, cfg config.Settings) (WordLookupResponse, error) {
	word := strings.TrimSpace(req.Word)
	if word == "" {
		return WordLookupResponse{}, errors.New("缺少查询词汇")
	}
	lang := defaultLang(req.Lang)
	if hasKana(word) || hasKanji(word) {
		lang = "ja"
	}

	provider := a.resolveProvider(cfg)
	prompt := fmt.Sprintf(`As EchoTalk's Wise Language Mentor, explain the %s word/phrase %q as used in this sentence: %q.
Return STRICTLY valid JSON:
{
  "word": %q,
  "lang": "%s",
  "reading": "Japanese Hiragana reading if ja, else empty string",
  "phonetic": "IPA for English (e.g. /ɪˈmɜːrs/) or Hepburn romaji+pitch for Japanese",
  "pos": "part of speech e.g. verb / 名词 / 惯用表达",
  "meaning": "concise accurate Chinese meaning",
  "contextNuance": "1 insightful Chinese sentence explaining the subtle feel/why this word shines in this exact sentence",
  "pronunciationTip": "1 concrete Chinese pronunciation tip (stress/linking or pitch/long vowel)",
  "example": "one fresh, natural short example sentence in %s",
  "exampleZh": "Chinese translation of example"
}`, lang, word, req.Context, word, lang, lang)

	var out WordLookupResponse
	if provider == "local" {
		if _, err := a.callLocalChatJSON(ctx, cfg.Local, "lookup", "You are EchoTalk's Wise Language Mentor. Return strictly valid JSON.", prompt, 0.2, 600, &out); err != nil {
			return WordLookupResponse{}, err
		}
		if out.Word == "" {
			out.Word = word
		}
		if out.Lang == "" {
			out.Lang = lang
		}
		return out, nil
	}
	if provider == "gemini" {
		if _, err := a.callGeminiTextJSON(ctx, cfg, []string{"gemini-3.5-flash-lite", "gemini-3.8-flash", cfg.Gemini.CoachModel}, prompt, 0.2, &out); err == nil && out.Meaning != "" {
			if out.Word == "" {
				out.Word = word
			}
			if out.Lang == "" {
				out.Lang = lang
			}
			return out, nil
		}
	} else if provider == "openai" || provider == "deepseek" {
		base, key, model := cfg.OpenAI.BaseURL, cfg.OpenAI.APIKey, cfg.OpenAI.CoachModel
		if provider == "deepseek" {
			base, key, model = cfg.DeepSeek.BaseURL, cfg.DeepSeek.APIKey, cfg.DeepSeek.Model
		}
		if base == "" {
			if provider == "deepseek" {
				base = "https://api.deepseek.com/v1"
			} else {
				base = "https://api.openai.com/v1"
			}
		}
		if model == "" {
			if provider == "deepseek" {
				model = "deepseek-chat"
			} else {
				model = "gpt-4o-mini"
			}
		}
		if err := a.callOpenAICompatJSON(ctx, base, key, model, "Return strictly valid JSON.", prompt, 0.2, &out); err == nil && out.Meaning != "" {
			if out.Word == "" {
				out.Word = word
			}
			if out.Lang == "" {
				out.Lang = lang
			}
			return out, nil
		}
	}

	meaning, romaji, err := a.freeTranslate(ctx, word, lang, "zh-CN")
	if err != nil {
		return WordLookupResponse{}, err
	}
	return WordLookupResponse{
		Word:          word,
		Lang:          lang,
		Phonetic:      romaji,
		Meaning:       meaning,
		ContextNuance: "在当前句中的含义；可点击上方「听标准音 / 0.75x 慢读」反复模仿。",
	}, nil
}

func hasKanji(s string) bool {
	for _, r := range s {
		if r >= 0x4E00 && r <= 0x9FFF {
			return true
		}
	}
	return false
}
