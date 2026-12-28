package coach

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
	"unicode"

	"echotalk/internal/config"
)

type HistoryTurn struct {
	Role string `json:"role"` // user | assistant
	Text string `json:"text"`
}

type TurnRequest struct {
	AudioBase64   string        `json:"audioBase64"`
	AudioMime     string        `json:"audioMime"` // audio/wav or audio/webm
	Transcript    string        `json:"transcript"`
	TargetLang    string        `json:"targetLang"`    // en | ja | mixed
	Level         string        `json:"level"`
	FeedbackStyle string        `json:"feedbackStyle"` // sage | sidecar | strict
	ScenarioID    string        `json:"scenarioId"`
	CoachOnly     bool          `json:"coachOnly"`            // true when running as Track B alongside Live WS
	LiveTurnID    string        `json:"liveTurnId,omitempty"` // Server-issued local /ws/live turnId to reuse single ASR safely
	MentorMemory  string        `json:"mentorMemory,omitempty"`
	History       []HistoryTurn `json:"history"`
}

type CodeSwitchFix struct {
	Chinese     string `json:"chinese"`
	Target      string `json:"target"`
	Reading     string `json:"reading"`
	Explanation string `json:"explanation"`
}

type PronunciationIssue struct {
	Word          string `json:"word"`
	HeardAs       string `json:"heardAs"`
	Standard      string `json:"standard"` // IPA or Kana + Pitch Accent
	IssueType     string `json:"issueType"`
	Tip           string `json:"tip"`
	EvidenceLevel string `json:"evidenceLevel,omitempty"` // Claim-level evidence: L1 (ASR text guess) | L2 (multimodal audio) | L3 (verified acoustic)
}

type VocabSuggestion struct {
	Word        string `json:"word"`
	Lang        string `json:"lang"`
	Reading     string `json:"reading"`
	Phonetic    string `json:"phonetic"`
	Translation string `json:"translation"`
	Tip         string `json:"tip"`
}

type AcousticPoint struct {
	T   float64  `json:"t"`             // seconds from speech start
	St  *float64 `json:"st"`            // speaker-normalized semitones relative to median F0 (null = unvoiced gap!)
	Rms float64  `json:"rms,omitempty"` // normalized energy 0..1
}

type AcousticQuality struct {
	OK             bool    `json:"ok"`
	SnrDB          float64 `json:"snrDb"`
	Clipped        bool    `json:"clipped"`
	SevereClipping bool    `json:"severeClipping,omitempty"`
	DurationMs     int     `json:"durationMs"`
	VoicedRatio    float64 `json:"voicedRatio"`
	Warning        string  `json:"warning,omitempty"`
}

type PitchAnalysis struct {
	Verdict        string   `json:"verdict"` // clear | review_suggested | insufficient_evidence
	OverlapBins    int      `json:"overlapBins,omitempty"`
	Correlation    *float64 `json:"correlation,omitempty"`
	MaeSt          *float64 `json:"maeSt,omitempty"`
	UserTrend      string   `json:"userTrend,omitempty"`
	RefTrend       string   `json:"refTrend,omitempty"`
	DirectionMatch *bool    `json:"directionMatch,omitempty"`
	PeakOffset     *float64 `json:"peakOffset,omitempty"`
	ValleyOffset   *float64 `json:"valleyOffset,omitempty"`
	Summary        string   `json:"summary"`
}

type DurationAnalysis struct {
	Verdict            string  `json:"verdict"` // clear | review_suggested | insufficient_evidence
	DurationMs         int     `json:"durationMs"`
	RefDurationMs      int     `json:"refDurationMs,omitempty"`
	DurationRatio      float64 `json:"durationRatio,omitempty"`
	InternalPauseMs    int     `json:"internalPauseMs,omitempty"`
	RefInternalPauseMs int     `json:"refInternalPauseMs,omitempty"`
	PauseMismatch      bool    `json:"pauseMismatch,omitempty"`
	Summary            string  `json:"summary"`
}

type AcousticReport struct {
	Available        bool              `json:"available"`
	EvaluationID     string            `json:"evaluationId,omitempty"` // Server-issued verified ID for idempotent profile recording
	EvidenceLevel    string            `json:"evidenceLevel"`          // L3 when Praat F0/duration measured
	Verdict          string            `json:"verdict"`                // clear | review_suggested | insufficient_evidence
	DurationMs       int               `json:"durationMs"`
	RefDurationMs    int               `json:"refDurationMs,omitempty"`
	DurationRatio    float64           `json:"durationRatio,omitempty"`
	MedianF0Hz       float64           `json:"medianF0Hz,omitempty"`
	PitchRangeSt     float64           `json:"pitchRangeSt,omitempty"`
	RefPitchRangeSt  float64           `json:"refPitchRangeSt,omitempty"`
	Quality          AcousticQuality   `json:"quality"`
	PitchAnalysis    *PitchAnalysis    `json:"pitchAnalysis,omitempty"`
	DurationAnalysis *DurationAnalysis `json:"durationAnalysis,omitempty"`
	PhonemeStatus    string            `json:"phonemeStatus,omitempty"` // not_evaluated | prosody_only
	PhonemeNotice    string            `json:"phonemeNotice,omitempty"`
	UserCurve        []AcousticPoint   `json:"userCurve"`
	RefCurve         []AcousticPoint   `json:"refCurve,omitempty"`
	Observations     []string          `json:"observations"`
}

type TurnResponse struct {
	UserHeard            string               `json:"userHeard"`
	VerbatimTranscript   string               `json:"verbatimTranscript"` // Faithful original speech preserving Chinese bridge words
	IntendedMeaning      string               `json:"intendedMeaning"`    // What user actually meant (in Chinese)
	DetectedTargetLang   string               `json:"detectedTargetLang"` // en | ja
	AudioAnalyzed        bool                 `json:"audioAnalyzed"`      // true when actual audio waveform was analyzed!
	EvidenceLevel        string               `json:"evidenceLevel"`      // L0 (text) | L1 (ASR) | L2 (multimodal audio) | L3 (acoustic F0/duration) | L4 (confirmed longitudinal)
	EvidenceLabel        string               `json:"evidenceLabel"`      // Honest Chinese label for UI
	PronunciationStatus  string               `json:"pronunciationStatus"` // none | unverified_hypothesis | review_suggested | clear
	NaturalRewrite       string               `json:"naturalRewrite"`
	NaturalRewriteKana   string               `json:"naturalRewriteKana"`
	NaturalRewriteRomaji string               `json:"naturalRewriteRomaji"`
	NaturalRewriteZh     string               `json:"naturalRewriteZh"`
	ElevatedRewrite      string               `json:"elevatedRewrite"`     // Refined / eloquent native phrasing
	ElevatedRewriteKana  string               `json:"elevatedRewriteKana"` // Kana reading if Japanese
	ElevatedRewriteZh    string               `json:"elevatedRewriteZh"`   // Chinese nuance translation
	NuanceDiff           string               `json:"nuanceDiff"`          // Difference in tone/nuance between natural & elevated
	MindsetShift         string               `json:"mindsetShift"`        // Phrasing/perspective shift into native intuition
	TopPriorityFix       string               `json:"topPriorityFix"`      // The single highest-leverage improvement right now
	SageInsight          string               `json:"sageInsight"`         // One warm, illuminating language/cultural principle
	ReformulationPrompt  string               `json:"reformulationPrompt"` // Gentle prompt inviting learner to re-speak without Chinese
	RecalledTargets      []string             `json:"recalledTargets,omitempty"`
	CodeSwitchFixes      []CodeSwitchFix      `json:"codeSwitchFixes"`
	PronunciationScore   int                  `json:"pronunciationScore"` // 0 = NOT acoustically evaluated (never fake 80/82!)
	AccuracyScore        int                  `json:"accuracyScore"`
	FluencyScore         int                  `json:"fluencyScore"`
	IntonationScore      int                  `json:"intonationScore"`
	PronunciationSummary string               `json:"pronunciationSummary"`
	PronunciationIssues  []PronunciationIssue `json:"pronunciationIssues"`
	LanguageSegments     []ASRSegment         `json:"languageSegments,omitempty"`
	Acoustic             *AcousticReport      `json:"acoustic,omitempty"`
	AIReply              string               `json:"aiReply"`
	AIReplyReading       string               `json:"aiReplyReading"`
	AIReplyRomaji        string               `json:"aiReplyRomaji"`
	AIReplyZh            string               `json:"aiReplyZh"`
	VocabSuggestions     []VocabSuggestion    `json:"vocabSuggestions"`
	EngineUsed           string               `json:"engineUsed"`
}

type ShadowRequest struct {
	TargetSentence string `json:"targetSentence"`
	TargetReading  string `json:"targetReading,omitempty"`
	TargetLang     string `json:"targetLang"`
	AudioBase64    string `json:"audioBase64"`
	AudioMime      string `json:"audioMime"`
	Transcript     string `json:"transcript"`
}

type ShadowResponse struct {
	Score         int                  `json:"score"` // 0 when no real acoustic analysis available
	Passed        bool                 `json:"passed"`
	AudioAnalyzed bool                 `json:"audioAnalyzed"`
	EvidenceLevel string               `json:"evidenceLevel"`
	EvidenceLabel string               `json:"evidenceLabel"`
	ContentStatus string               `json:"contentStatus,omitempty"` // matched | mismatch | insufficient_evidence
	ProsodyStatus string               `json:"prosodyStatus,omitempty"` // clear | review_suggested | insufficient_evidence
	PhonemeStatus string               `json:"phonemeStatus,omitempty"` // not_evaluated | evaluated
	HeardAs       string               `json:"heardAs"`
	Feedback      string               `json:"feedback"`
	Issues        []PronunciationIssue `json:"issues"`
	Acoustic      *AcousticReport      `json:"acoustic,omitempty"`
	EngineUsed    string               `json:"engineUsed"`
}

type Analyzer struct {
	client *http.Client
}

func NewAnalyzer(client *http.Client) *Analyzer {
	if client == nil {
		client = &http.Client{Timeout: 60 * time.Second}
	}
	return &Analyzer{client: client}
}

func (a *Analyzer) doJSON(ctx context.Context, method, endpoint string, headers map[string]string, body any, out any) error {
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, endpoint, reader)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "EchoTalk/1.0")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := a.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 6<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		snippet := string(data)
		if len(snippet) > 220 {
			snippet = snippet[:220]
		}
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(snippet))
	}
	return json.Unmarshal(data, out)
}

func extractJSONObject(raw string) []byte {
	s := strings.TrimSpace(raw)
	if idx := strings.Index(s, "```"); idx != -1 {
		s = strings.TrimPrefix(s[idx+3:], "json")
		s = strings.TrimPrefix(s, "JSON")
		if end := strings.Index(s, "```"); end != -1 {
			s = s[:end]
		}
	}
	start := strings.IndexByte(s, '{')
	end := strings.LastIndexByte(s, '}')
	if start != -1 && end > start {
		return []byte(s[start : end+1])
	}
	return []byte(s)
}

func (a *Analyzer) resolveProvider(cfg config.Settings) string {
	// Strict Offline Policy: NEVER fall back to any cloud API!
	if cfg.OfflineStrict || cfg.Engine == "local" {
		return "local"
	}
	switch cfg.Engine {
	case "gemini":
		if strings.TrimSpace(cfg.Gemini.APIKey) != "" {
			return "gemini"
		}
	case "openai":
		if strings.TrimSpace(cfg.OpenAI.APIKey) != "" {
			return "openai"
		}
	case "deepseek":
		if strings.TrimSpace(cfg.DeepSeek.APIKey) != "" {
			return "deepseek"
		}
	case "free":
		return "free"
	}
	// Auto priority: Gemini (best multimodal audio) -> OpenAI -> DeepSeek -> Free
	if strings.TrimSpace(cfg.Gemini.APIKey) != "" {
		return "gemini"
	}
	if strings.TrimSpace(cfg.OpenAI.APIKey) != "" {
		return "openai"
	}
	if strings.TrimSpace(cfg.DeepSeek.APIKey) != "" {
		return "deepseek"
	}
	return "free"
}

func buildCoachPrompt(req TurnRequest, hasAudio bool) string {
	sc := FindScenario(req.ScenarioID)
	langDesc := "English (en)"
	if req.TargetLang == "ja" {
		langDesc = "Japanese (ja)"
	} else if req.TargetLang == "mixed" {
		langDesc = "English or Japanese (auto-match whichever foreign language the user is mainly practicing; if mostly Chinese, translate/coach into Japanese if Japanese words appear, otherwise English)"
	}

	var histBuf strings.Builder
	start := 0
	if len(req.History) > 6 {
		start = len(req.History) - 6
	}
	for _, h := range req.History[start:] {
		histBuf.WriteString(fmt.Sprintf("%s: %s\n", h.Role, h.Text))
	}

	audioInstr := `You are receiving the learner's ACTUAL VOICE AUDIO recording!
Listen carefully to their real pronunciation waveform (vowel quality, consonants like /θ/ /r/ /l/ /v/, English word stress & linking; Japanese long vowels 長音, geminate 促音 っ, voiced/unvoiced 清浊音, and pitch accent).
Do NOT ignore pronunciation flaws just because you can guess the intended word! Give honest, encouraging, actionable phonetic tips in Chinese.`
	if !hasAudio {
		audioInstr = `You are receiving text/STT transcript ONLY (L0/L1 — NO raw audio waveform).
STRICT HONESTY RULE: Do NOT fabricate acoustic pronunciation scores or claim you heard specific mispronunciations! Set pronunciationScore, accuracyScore, fluencyScore, intonationScore to 0 and pronunciationIssues to [] (empty array). Focus 100% on natural/elevated phrasing, nuance, mindset shift, and code-switch upgrades.`
	}

	replyInstr := fmt.Sprintf(`Also generate a calm, warm, thoughtful spoken reply in the target language (%s) as a wise bilingual scholar continuing the scenario "%s" (%s), 2-3 graceful sentences matching level "%s", ending with one illuminating open-ended question (avoid hollow generic praise).`, langDesc, sc.Title, sc.RolePrompt, req.Level)
	if req.CoachOnly {
		replyInstr = `CoachOnly mode is TRUE: leave aiReply, aiReplyReading, aiReplyRomaji, aiReplyZh as empty strings and focus 100% on deep, insightful Sage pronunciation, mindset, and code-switching analysis.`
	}

	memBlock := ""
	if strings.TrimSpace(req.MentorMemory) != "" {
		memBlock = "\n" + strings.TrimSpace(req.MentorMemory) + "\n"
	}

	return fmt.Sprintf(`You are EchoTalk's Wise Language Mentor — a calm, warm, deeply perceptive English & Japanese scholar teaching a native Chinese learner over tea.
Target language: %s. Learner level: %s.
CODE-SWITCHING: The learner frequently mixes Mandarin Chinese into English or Japanese speech when they forget a word (e.g. "I went to 那个 图书馆 yesterday" or "昨日 那个 电影 を見ました"). Understand everything effortlessly!
TEACHING VOICE (WISE SCHOLAR):
- Be warm, unhurried, lucid, and insightful — never robotic or preachy, never hollow flattery.
- Cut straight to the underlying "why": explain the mindset shift between Chinese phrasing and native %s intuition, distinguish everyday vs. refined nuance, and spotlight the ONE highest-leverage improvement.
%s
%s%s
Recent conversation:
%s
Optional transcript hint from client: %q

Return STRICTLY valid JSON (no markdown outside JSON) with these exact keys:
{
  "userHeard": "verbatim transcription of what user actually said, preserving any mixed Chinese",
  "verbatimTranscript": "exact same verbatim transcript preserving mixed Chinese",
  "intendedMeaning": "concise Chinese rendering of what the user meant to express",
  "detectedTargetLang": "en or ja",
  "naturalRewrite": "everyday idiomatic target-language version of the user's utterance (seamlessly replacing any mixed Chinese)",
  "naturalRewriteKana": "if Japanese, full Hiragana/Katakana reading of naturalRewrite; else empty string",
  "naturalRewriteRomaji": "if Japanese, Hepburn Romaji of naturalRewrite; else empty string",
  "naturalRewriteZh": "natural Chinese meaning of naturalRewrite",
  "elevatedRewrite": "a more graceful, eloquent, or vivid native-level version of the same thought",
  "elevatedRewriteKana": "if Japanese, full Kana reading of elevatedRewrite; else empty string",
  "elevatedRewriteZh": "Chinese rendering capturing the subtle elevated tone",
  "nuanceDiff": "1-2 concise Chinese sentences contrasting the subtle feel/occasion of naturalRewrite vs elevatedRewrite (avoid blaming everything on 'Chinese thinking' — consider politeness, context, style)",
  "mindsetShift": "1-2 insightful Chinese sentences explaining why native speakers prefer this structure/wording in this context",
  "topPriorityFix": "the SINGLE highest-leverage improvement right now (<= 45 Chinese chars)",
  "sageInsight": "1 warm, illuminating Chinese takeaway — a reusable linguistic principle, rhythm rule, or English/Japanese cultural nuance",
  "reformulationPrompt": "if user mixed in Chinese or had an awkward phrasing, 1 short warm Chinese invitation asking them to re-speak naturalRewrite without Chinese; else empty string",
  "codeSwitchFixes": [
    {"chinese": "the Chinese phrase user mixed in", "target": "idiomatic English or Japanese replacement", "reading": "IPA or Japanese Kana", "explanation": "short Chinese tip <= 25 chars"}
  ],
  "pronunciationScore": 0,
  "accuracyScore": 0,
  "fluencyScore": 0,
  "intonationScore": 0,
  "pronunciationSummary": "if audio was provided, 1-2 warm concrete Chinese sentences summarizing audible strengths & key adjustment; if text-only, say 仅收到文字，本次专注表达与思维精修",
  "pronunciationIssues": [
    {"word": "specific word the user ACTUALLY spoke in target language (NEVER a Chinese bridge word!)", "heardAs": "what it sounded like", "standard": "IPA e.g. /θruː/ or Kana+pitch e.g. きって [0]", "issueType": "重音/元音/连读/长短音/促音/音调", "tip": "actionable Chinese mouth/tongue/rhythm tip <= 40 chars"}
  ],
  "aiReply": "calm, thoughtful conversational reply in target language (or empty if coachOnly)",
  "aiReplyReading": "if Japanese reply, Hiragana reading; else empty",
  "aiReplyRomaji": "if Japanese reply, Romaji; else empty",
  "aiReplyZh": "Chinese translation of aiReply",
  "vocabSuggestions": [
    {"word": "useful word/phrase", "lang": "en or ja", "reading": "Japanese Kana if ja else empty", "phonetic": "IPA or Romaji", "translation": "concise Chinese meaning", "tip": "short usage/pronunciation note"}
  ]
}`, langDesc, req.Level, langDesc, audioInstr, replyInstr, memBlock, histBuf.String(), req.Transcript)
}

func (a *Analyzer) AnalyzeTurn(ctx context.Context, req TurnRequest, cfg config.Settings) (TurnResponse, error) {
	if strings.TrimSpace(req.AudioBase64) == "" && strings.TrimSpace(req.Transcript) == "" {
		return TurnResponse{}, errors.New("请先说话录音或输入内容")
	}
	provider := a.resolveProvider(cfg)
	hasAudio := strings.TrimSpace(req.AudioBase64) != ""

	switch provider {
	case "local":
		return a.analyzeWithLocal(ctx, req, cfg, hasAudio)
	case "gemini":
		return a.analyzeWithGemini(ctx, req, cfg, hasAudio)
	case "openai":
		return a.analyzeWithOpenAI(ctx, req, cfg, hasAudio)
	case "deepseek":
		return a.analyzeWithDeepSeek(ctx, req, cfg)
	default:
		return a.analyzeFreeDemo(ctx, req)
	}
}

func finalizeEvidenceFields(out *TurnResponse, hasAudio bool) {
	if out.VerbatimTranscript == "" {
		out.VerbatimTranscript = out.UserHeard
	}
	if out.UserHeard == "" {
		out.UserHeard = out.VerbatimTranscript
	}
	if out.IntendedMeaning == "" {
		out.IntendedMeaning = out.NaturalRewriteZh
	}
	if !hasAudio {
		// Strict L0/L1 honesty: never emit fake acoustic scores when no audio waveform was analyzed!
		out.AudioAnalyzed = false
		out.PronunciationScore = 0
		out.AccuracyScore = 0
		out.FluencyScore = 0
		out.IntonationScore = 0
		out.PronunciationIssues = []PronunciationIssue{}
		out.EvidenceLevel = "L0"
		out.EvidenceLabel = "L0 文本表达分析（未做听音评测）"
		out.PronunciationStatus = "none"
		return
	}
	out.AudioAnalyzed = true
	// Stamp claim-level evidence on multimodal audio issues (Gemini / GPT-4o-audio actually heard the waveform -> L2)
	for i := range out.PronunciationIssues {
		if out.PronunciationIssues[i].EvidenceLevel == "" {
			out.PronunciationIssues[i].EvidenceLevel = "L2"
		}
	}
	if out.Acoustic != nil && out.Acoustic.Available && (out.Acoustic.Verdict == "clear" || out.Acoustic.Verdict == "review_suggested") {
		out.EvidenceLevel = "L3"
		out.EvidenceLabel = "L3 声学测量 + L2 多模态听音剖析"
		out.PronunciationStatus = out.Acoustic.Verdict
	} else {
		out.EvidenceLevel = "L2"
		out.EvidenceLabel = "L2 真实录音多模态听感诊断"
		if len(out.PronunciationIssues) > 0 {
			out.PronunciationStatus = "review_suggested"
		} else {
			out.PronunciationStatus = "clear"
		}
	}
}

func (a *Analyzer) analyzeWithGemini(ctx context.Context, req TurnRequest, cfg config.Settings, hasAudio bool) (TurnResponse, error) {
	model := cfg.Gemini.CoachModel
	if model == "" {
		model = "gemini-3.8-flash"
	}
	prompt := buildCoachPrompt(req, hasAudio)
	parts := []any{map[string]any{"text": prompt}}
	if hasAudio {
		mime := req.AudioMime
		if mime == "" {
			mime = "audio/wav"
		}
		parts = append(parts, map[string]any{
			"inlineData": map[string]string{
				"mimeType": mime,
				"data":     stripDataURLPrefix(req.AudioBase64),
			},
		})
	}

	endpoint := fmt.Sprintf(
		"https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s",
		url.PathEscape(model),
		url.QueryEscape(strings.TrimSpace(cfg.Gemini.APIKey)),
	)
	genCfg := map[string]any{
		"temperature":      0.3,
		"responseMimeType": "application/json",
	}
	lowModel := strings.ToLower(model)
	if strings.Contains(lowModel, "gemini-4") || strings.Contains(lowModel, "gemini-3") {
		genCfg["thinkingConfig"] = map[string]any{"thinkingLevel": "low"}
	}
	payload := map[string]any{
		"contents":         []map[string]any{{"role": "user", "parts": parts}},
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
		return TurnResponse{}, fmt.Errorf("Gemini 分析失败: %w", err)
	}
	if len(resp.Candidates) == 0 {
		return TurnResponse{}, errors.New("Gemini 未返回有效分析结果")
	}
	var sb strings.Builder
	for _, p := range resp.Candidates[0].Content.Parts {
		sb.WriteString(p.Text)
	}
	var out TurnResponse
	if err := json.Unmarshal(extractJSONObject(sb.String()), &out); err != nil {
		return TurnResponse{}, fmt.Errorf("Gemini JSON 解析失败: %w", err)
	}
	out.AudioAnalyzed = hasAudio
	out.EngineUsed = "gemini:" + model
	if out.DetectedTargetLang == "" {
		out.DetectedTargetLang = defaultLang(req.TargetLang)
	}
	finalizeEvidenceFields(&out, hasAudio)
	return out, nil
}

func (a *Analyzer) analyzeWithOpenAI(ctx context.Context, req TurnRequest, cfg config.Settings, hasAudio bool) (TurnResponse, error) {
	base := strings.TrimRight(cfg.OpenAI.BaseURL, "/")
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	headers := map[string]string{
		"Content-Type":  "application/json",
		"Authorization": "Bearer " + strings.TrimSpace(cfg.OpenAI.APIKey),
	}

	// First try true audio input with gpt-4o-audio-preview when WAV audio is present
	if hasAudio && (req.AudioMime == "" || strings.Contains(req.AudioMime, "wav")) {
		prompt := buildCoachPrompt(req, true)
		payload := map[string]any{
			"model":       "gpt-4o-mini-audio-preview",
			"modalities":  []string{"text"},
			"temperature": 0.3,
			"messages": []any{
				map[string]any{
					"role": "user",
					"content": []any{
						map[string]any{"type": "text", "text": prompt},
						map[string]any{
							"type": "input_audio",
							"input_audio": map[string]string{
								"data":   stripDataURLPrefix(req.AudioBase64),
								"format": "wav",
							},
						},
					},
				},
			},
		}
		var resp struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := a.doJSON(ctx, http.MethodPost, base+"/chat/completions", headers, payload, &resp); err == nil && len(resp.Choices) > 0 {
			var out TurnResponse
			if json.Unmarshal(extractJSONObject(resp.Choices[0].Message.Content), &out) == nil && (out.NaturalRewrite != "" || out.AIReply != "") {
				out.AudioAnalyzed = true
				out.EngineUsed = "openai:gpt-4o-mini-audio-preview"
				if out.DetectedTargetLang == "" {
					out.DetectedTargetLang = defaultLang(req.TargetLang)
				}
				finalizeEvidenceFields(&out, true)
				return out, nil
			}
		}
	}

	// Fallback: standard OpenAI text chat completions using transcript
	if strings.TrimSpace(req.Transcript) == "" {
		return TurnResponse{}, errors.New("当前 OpenAI 端点不支持直接音频输入，且未检测到文字转录。请在 Chrome 浏览器开启麦克风语音识别，或改用 Gemini API Key 进行原生听音纠音。")
	}
	model := cfg.OpenAI.CoachModel
	if model == "" {
		model = "gpt-4o-mini"
	}
	return a.callTextCoachOpenAICompat(ctx, base, cfg.OpenAI.APIKey, model, "openai:"+model, req)
}

func (a *Analyzer) analyzeWithDeepSeek(ctx context.Context, req TurnRequest, cfg config.Settings) (TurnResponse, error) {
	if strings.TrimSpace(req.Transcript) == "" {
		return TurnResponse{}, errors.New("DeepSeek 仅支持文本/语音转文字模式：请使用 Chrome 浏览器说话（自动转写）或直接输入混说文本；如需直接听音波形纠音请配置 Gemini API Key。")
	}
	base := strings.TrimRight(cfg.DeepSeek.BaseURL, "/")
	if base == "" {
		base = "https://api.deepseek.com/v1"
	}
	model := cfg.DeepSeek.Model
	if model == "" {
		model = "deepseek-chat"
	}
	return a.callTextCoachOpenAICompat(ctx, base, cfg.DeepSeek.APIKey, model, "deepseek:"+model, req)
}

func (a *Analyzer) callTextCoachOpenAICompat(ctx context.Context, base, apiKey, model, tag string, req TurnRequest) (TurnResponse, error) {
	prompt := buildCoachPrompt(req, false)
	payload := map[string]any{
		"model":           model,
		"temperature":     0.3,
		"response_format": map[string]string{"type": "json_object"},
		"messages": []any{
			map[string]string{"role": "system", "content": "You are EchoTalk bilingual speaking coach. Return strictly valid JSON."},
			map[string]string{"role": "user", "content": prompt},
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
	if err := a.doJSON(ctx, http.MethodPost, base+"/chat/completions", headers, payload, &resp); err != nil {
		return TurnResponse{}, err
	}
	if len(resp.Choices) == 0 {
		return TurnResponse{}, errors.New("AI 未返回有效内容")
	}
	var out TurnResponse
	if err := json.Unmarshal(extractJSONObject(resp.Choices[0].Message.Content), &out); err != nil {
		return TurnResponse{}, fmt.Errorf("AI 返回格式解析失败: %w", err)
	}
	out.AudioAnalyzed = false
	out.EngineUsed = tag
	if out.UserHeard == "" {
		out.UserHeard = req.Transcript
	}
	if out.DetectedTargetLang == "" {
		out.DetectedTargetLang = defaultLang(req.TargetLang)
	}
	finalizeEvidenceFields(&out, false)
	return out, nil
}

// Zero-Key Free Demo Coach: translates mixed zh+en/ja into clean target language + gives interactive reply!
func (a *Analyzer) analyzeFreeDemo(ctx context.Context, req TurnRequest) (TurnResponse, error) {
	text := strings.TrimSpace(req.Transcript)
	if text == "" {
		return TurnResponse{}, errors.New("当前处于「免费免 Key 体验模式」：请允许浏览器语音识别说话或直接输入中英/中日混说句子。填入 Gemini API Key 即可解锁「真·波形听音纠音 + 实时全双工语音对话」！")
	}

	targetLang := defaultLang(req.TargetLang)
	if req.TargetLang == "mixed" {
		if hasKana(text) {
			targetLang = "ja"
		} else {
			targetLang = "en"
		}
	}

	tl := "en"
	if targetLang == "ja" {
		tl = "ja"
	}
	rewrite, romaji, err := a.freeTranslate(ctx, text, "auto", tl)
	if err != nil {
		rewrite = text
	}
	zhMeaning, _, _ := a.freeTranslate(ctx, rewrite, tl, "zh-CN")
	if zhMeaning == "" {
		zhMeaning = text
	}

	// Detect mixed Chinese segments for helpful code-switch card
	reZh := regexp.MustCompile(`[\p{Han}]{2,12}`)
	var fixes []CodeSwitchFix
	if targetLang == "en" {
		for _, seg := range reZh.FindAllString(text, 3) {
			enSeg, _, tErr := a.freeTranslate(ctx, seg, "zh-CN", "en")
			if tErr == nil && enSeg != "" {
				fixes = append(fixes, CodeSwitchFix{
					Chinese:     seg,
					Target:      enSeg,
					Explanation: "已帮你把夹杂的中文转换成英文",
				})
			}
		}
	}

	reply := "Got it! That sounds really interesting. Could you tell me a bit more about it?"
	replyZh := "我听懂啦！听起来真有意思，能再多跟我聊聊吗？（提示：在设置中填入 Gemini 或 DeepSeek Key 后，AI 会结合上下文深度自由对话并逐词听音纠音）"
	replyRomaji := ""
	if targetLang == "ja" {
		reply = "なるほど！すごくいいですね。もう少し詳しく教えてもらえますか？"
		replyRomaji = "Naruhodo! Sugoku ii desu ne. Mou sukoshi kuwashiku oshiete moraemasu ka?"
		replyZh = "原来如此！真不错呢，能再跟我详细说说吗？（填入 Gemini Key 可解锁实时全双工日语对话与波形听音纠音）"
	}
	if req.CoachOnly {
		reply, replyZh, replyRomaji = "", "", ""
	}

	return TurnResponse{
		UserHeard:            text,
		VerbatimTranscript:   text,
		IntendedMeaning:      zhMeaning,
		DetectedTargetLang:   targetLang,
		AudioAnalyzed:        false,
		EvidenceLevel:        "L0",
		EvidenceLabel:        "L0 免费文本体验（未做听音评测）",
		PronunciationStatus:  "none",
		NaturalRewrite:       rewrite,
		NaturalRewriteRomaji: romaji,
		NaturalRewriteZh:     zhMeaning,
		MindsetShift:         "免费体验模式已为你转换整句目标语表达；开启本地离线 MLX 引擎或配置 Gemini Key 后，智者导师将结合真实声学特征逐句剖析。",
		SageInsight:          "语言不是逐词翻译，而是用另一种节拍重新描述同一个画面。",
		CodeSwitchFixes:      fixes,
		PronunciationScore:   0,
		AccuracyScore:        0,
		FluencyScore:         0,
		IntonationScore:      0,
		PronunciationSummary: "当前为免费文本/转写体验模式（L0），不伪造发音分数。切换到「🛡 纯离线本地引擎」或配置 Gemini Key 可启用真实声学测量与听音剖析。",
		PronunciationIssues:  []PronunciationIssue{},
		AIReply:              reply,
		AIReplyRomaji:        replyRomaji,
		AIReplyZh:            replyZh,
		VocabSuggestions: []VocabSuggestion{
			{
				Word:        rewrite,
				Lang:        targetLang,
				Phonetic:    romaji,
				Translation: zhMeaning,
				Tip:         "对话整句表达，可收藏反复跟读",
			},
		},
		EngineUsed: "free-demo",
	}, nil
}

// EvaluateShadowing scores a dedicated single-sentence shadowing recording against the target sentence.
func (a *Analyzer) EvaluateShadowing(ctx context.Context, req ShadowRequest, cfg config.Settings) (ShadowResponse, error) {
	if strings.TrimSpace(req.TargetSentence) == "" {
		return ShadowResponse{}, errors.New("缺少跟读参考句")
	}
	provider := a.resolveProvider(cfg)
	hasAudio := strings.TrimSpace(req.AudioBase64) != ""

	if provider == "local" {
		return a.evaluateShadowingLocal(ctx, req, cfg, hasAudio)
	}

	if provider == "gemini" && hasAudio {
		model := cfg.Gemini.CoachModel
		if model == "" {
			model = "gemini-3.8-flash"
		}
		mime := req.AudioMime
		if mime == "" {
			mime = "audio/wav"
		}
		prompt := fmt.Sprintf(`You are a strict yet encouraging pronunciation coach.
The learner is shadowing this reference sentence (%s):
%q
Listen carefully to the attached audio recording of the learner reading it aloud.
Evaluate pronunciation accuracy, vowel/consonant clarity, word stress/linking (for English) or long vowels/sokuon/pitch accent (for Japanese), and natural rhythm.
Return STRICTLY valid JSON:
{
  "score": 88,
  "passed": true,
  "heardAs": "what you heard the learner actually say",
  "feedback": "1-2 concise encouraging Chinese sentences explaining what sounded great and what to adjust next",
  "issues": [
    {"word": "word", "heardAs": "how learner pronounced it", "standard": "IPA or Kana+pitch", "issueType": "元音/辅音/重音/长短音/促音/语调", "tip": "actionable Chinese mouth/tongue tip <= 40 chars"}
  ]
}`, req.TargetLang, req.TargetSentence)

		endpoint := fmt.Sprintf(
			"https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent?key=%s",
			url.PathEscape(model),
			url.QueryEscape(strings.TrimSpace(cfg.Gemini.APIKey)),
		)
		genCfg := map[string]any{"temperature": 0.2, "responseMimeType": "application/json"}
		lowModel := strings.ToLower(model)
		if strings.Contains(lowModel, "gemini-4") || strings.Contains(lowModel, "gemini-3") {
			genCfg["thinkingConfig"] = map[string]any{"thinkingLevel": "low"}
		}
		payload := map[string]any{
			"contents": []map[string]any{{
				"role": "user",
				"parts": []any{
					map[string]any{"text": prompt},
					map[string]any{"inlineData": map[string]string{"mimeType": mime, "data": stripDataURLPrefix(req.AudioBase64)}},
				},
			}},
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
			return ShadowResponse{}, err
		}
		if len(resp.Candidates) == 0 {
			return ShadowResponse{}, errors.New("Gemini 未返回评分结果")
		}
		var sb strings.Builder
		for _, p := range resp.Candidates[0].Content.Parts {
			sb.WriteString(p.Text)
		}
		var out ShadowResponse
		if err := json.Unmarshal(extractJSONObject(sb.String()), &out); err != nil {
			return ShadowResponse{}, err
		}
		out.AudioAnalyzed = true
		out.EvidenceLevel = "L2"
		out.EvidenceLabel = "L2 真实录音多模态听音评分"
		out.Passed = out.Score >= 80
		out.EngineUsed = "gemini:" + model
		return out, nil
	}

	// Honest L1 fallback: NEVER fabricate a fake 75 or 95 pronunciation score from text match alone!
	heard := strings.TrimSpace(req.Transcript)
	msg := "当前未接入听音/声学模型（L1 仅记录转写），暂不给出虚拟发音打分。你可以点击「▶ 听自己的跟读」对比标准示范，或开启「🛡 纯离线本地声学引擎」/ 配置 Gemini Key 获得真实听音分析。"
	if heard == "" {
		msg = "已录下你的原声！可点击回放与标准示范音对照；开启本地声学引擎或配置 Gemini Key 后可进行真实 F0 曲线与听音评测。"
	}
	return ShadowResponse{
		Score:         0,
		Passed:        false,
		AudioAnalyzed: false,
		EvidenceLevel: "L1",
		EvidenceLabel: "L1 仅录下原声（未做声学评测）",
		HeardAs:       heard,
		Feedback:      msg,
		Issues:        []PronunciationIssue{},
		EngineUsed:    provider,
	}, nil
}

var (
	reJaStripPunct = regexp.MustCompile(`[\s。、，,．.！？!?「」『』（）()・…\-\~〜'"“”‘’]+`)
	quoteReplacer  = strings.NewReplacer(
		"’", "'", "‘", "'", "ʼ", "'", "＇", "'", "`", "'",
		"“", `"`, "”", `"`, "＂", `"`,
	)
)

func normalizeQuotesAndWidth(s string) string {
	s = quoteReplacer.Replace(s)
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		// Fullwidth ASCII -> standard ASCII
		if r >= 0xFF01 && r <= 0xFF5E {
			r -= 0xFEE0
		}
		b.WriteRune(r)
	}
	return b.String()
}

func katakanaToHiragana(s string) []rune {
	var out []rune
	for _, r := range s {
		if r >= 0x30A1 && r <= 0x30F6 {
			r -= 0x60
		}
		out = append(out, r)
	}
	return out
}

func hasCJKRune(s string) bool {
	for _, r := range s {
		if (r >= 0x3040 && r <= 0x30FF) || (r >= 0x4E00 && r <= 0x9FFF) || (r >= 0xFF65 && r <= 0xFF9F) {
			return true
		}
	}
	return false
}

func isKanjiRune(r rune) bool {
	return r >= 0x4E00 && r <= 0x9FFF
}

func hasKanjiRune(rs []rune) bool {
	for _, r := range rs {
		if isKanjiRune(r) {
			return true
		}
	}
	return false
}

func tokenizeWordsUnicode(s string) []string {
	var tokens []string
	var cur []rune
	flush := func() {
		// Trim leading/trailing apostrophes around words (e.g. 'hello' -> hello) while preserving internal contractions (i'm, don't)
		for len(cur) > 0 && cur[0] == '\'' {
			cur = cur[1:]
		}
		for len(cur) > 0 && cur[len(cur)-1] == '\'' {
			cur = cur[:len(cur)-1]
		}
		if len(cur) > 0 {
			tokens = append(tokens, string(cur))
		}
		cur = cur[:0]
	}
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsNumber(r) || r == '\'' {
			// Separate individual CJK characters as distinct tokens so extra Chinese/Japanese words are NEVER ignored!
			if (r >= 0x3040 && r <= 0x30FF) || (r >= 0x4E00 && r <= 0x9FFF) {
				flush()
				tokens = append(tokens, string(r))
				continue
			}
			cur = append(cur, r)
		} else {
			flush()
		}
	}
	flush()
	return tokens
}

// kanjiKanaSkeletonCompatible checks whether a Kanji+Kana sequence (e.g. "私は学生です")
// aligns structurally with a pure-Kana sequence (e.g. "わたしはがくせいです") along all shared Kana anchors.
func kanjiKanaSkeletonCompatible(withKanji, pureKana []rune) bool {
	type seg struct {
		isKanji bool
		runes   []rune
	}
	var segs []seg
	for _, r := range withKanji {
		k := isKanjiRune(r)
		if len(segs) == 0 || segs[len(segs)-1].isKanji != k {
			segs = append(segs, seg{isKanji: k, runes: []rune{r}})
		} else {
			segs[len(segs)-1].runes = append(segs[len(segs)-1].runes, r)
		}
	}
	var match func(si, ki int) bool
	match = func(si, ki int) bool {
		if si == len(segs) {
			return ki == len(pureKana)
		}
		cur := segs[si]
		if !cur.isKanji {
			need := len(cur.runes)
			if ki+need > len(pureKana) {
				return false
			}
			for j := 0; j < need; j++ {
				if pureKana[ki+j] != cur.runes[j] {
					return false
				}
			}
			return match(si+1, ki+need)
		}
		// Each Kanji character corresponds to 1..4 Kana morae
		minK := len(cur.runes)
		maxK := len(cur.runes) * 4
		for take := minK; take <= maxK && ki+take <= len(pureKana); take++ {
			if match(si+1, ki+take) {
				return true
			}
		}
		return false
	}
	return match(0, 0)
}

func editDistanceStrings(a, b []string) int {
	m, n := len(a), len(b)
	dp := make([]int, n+1)
	for j := 0; j <= n; j++ {
		dp[j] = j
	}
	for i := 1; i <= m; i++ {
		prev := dp[0]
		dp[0] = i
		for j := 1; j <= n; j++ {
			tmp := dp[j]
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			dp[j] = min(dp[j]+1, min(dp[j-1]+1, prev+cost))
			prev = tmp
		}
	}
	return dp[n]
}

func editDistanceRunes(a, b []rune) int {
	m, n := len(a), len(b)
	dp := make([]int, n+1)
	for j := 0; j <= n; j++ {
		dp[j] = j
	}
	for i := 1; i <= m; i++ {
		prev := dp[0]
		dp[0] = i
		for j := 1; j <= n; j++ {
			tmp := dp[j]
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			dp[j] = min(dp[j]+1, min(dp[j-1]+1, prev+cost))
			prev = tmp
		}
	}
	return dp[n]
}

// VerifyShadowContentMatch strictly verifies whether the recognized transcript matches the target shadowing text.
func VerifyShadowContentMatch(lang, target, heard string) (string, int) {
	return VerifyShadowContentMatchWithReading(lang, target, "", heard)
}

// VerifyShadowContentMatchWithReading compares actual spoken transcript against target sentence (+ optional Kana reading):
// - Empty transcript -> ("insufficient_evidence", 0) (NEVER passes!)
// - Normalizes curly/straight apostrophes ("I’m fine" == "I'm fine") & Katakana/Hiragana
// - Rejects extra Chinese/non-target tokens ("我在说 think 这个单词" -> "mismatch")
// - Uses provided Kana reading for Japanese Kanji equivalence; when no reading is available and Kanji vs Kana differs along compatible Kana anchors, returns "insufficient_evidence" rather than false rejection or unverified certification.
func VerifyShadowContentMatchWithReading(lang, target, targetReading, heard string) (string, int) {
	tRaw := strings.TrimSpace(normalizeQuotesAndWidth(target))
	hRaw := strings.TrimSpace(normalizeQuotesAndWidth(heard))
	rRaw := strings.TrimSpace(normalizeQuotesAndWidth(targetReading))
	if tRaw == "" || hRaw == "" {
		return "insufficient_evidence", 0
	}
	if lang == "ja" || hasKana(tRaw) {
		tRunes := katakanaToHiragana(strings.ToLower(reJaStripPunct.ReplaceAllString(tRaw, "")))
		hRunes := katakanaToHiragana(strings.ToLower(reJaStripPunct.ReplaceAllString(hRaw, "")))
		if len(tRunes) == 0 || len(hRunes) == 0 {
			return "insufficient_evidence", 0
		}
		scorePair := func(ref, got []rune) (string, int) {
			dist := editDistanceRunes(ref, got)
			denom := max(len(ref), len(got))
			sim := int(float64(denom-dist) / float64(denom) * 100)
			if len(ref) <= 5 {
				if dist == 0 {
					return "matched", 100
				}
				return "mismatch", sim
			}
			if sim >= 85 {
				return "matched", sim
			}
			return "mismatch", sim
		}

		st, sim := scorePair(tRunes, hRunes)
		if st == "matched" {
			return "matched", sim
		}
		// Check explicit Kana reading when available (e.g. "私は学生です" with reading "わたしはがくせいです")
		if rRaw != "" {
			rRunes := katakanaToHiragana(strings.ToLower(reJaStripPunct.ReplaceAllString(rRaw, "")))
			if len(rRunes) > 0 && !hasKanjiRune(rRunes) {
				if rSt, rSim := scorePair(rRunes, hRunes); rSt == "matched" {
					return "matched", rSim
				} else if !hasKanjiRune(hRunes) {
					return "mismatch", rSim
				}
			}
		}
		// Without an explicit reading dictionary, if one side contains Kanji and the other is pure Kana:
		// reject incompatible Kana skeletons as mismatch, otherwise report insufficient_evidence honestly.
		tHasKanji, hHasKanji := hasKanjiRune(tRunes), hasKanjiRune(hRunes)
		if tHasKanji != hHasKanji {
			var withK, pureK []rune
			if tHasKanji {
				withK, pureK = tRunes, hRunes
			} else {
				withK, pureK = hRunes, tRunes
			}
			if kanjiKanaSkeletonCompatible(withK, pureK) {
				return "insufficient_evidence", sim
			}
		}
		return "mismatch", sim
	}

	// English shadowing: extra Chinese/Japanese characters in transcript are NEVER ignored!
	if hasCJKRune(hRaw) && !hasCJKRune(tRaw) {
		return "mismatch", 0
	}
	tWords := tokenizeWordsUnicode(tRaw)
	hWords := tokenizeWordsUnicode(hRaw)
	if len(tWords) == 0 || len(hWords) == 0 {
		return "insufficient_evidence", 0
	}
	dist := editDistanceStrings(tWords, hWords)
	denom := max(len(tWords), len(hWords))
	sim := int(float64(denom-dist) / float64(denom) * 100)
	if len(tWords) <= 3 {
		if dist == 0 {
			return "matched", 100
		}
		return "mismatch", sim
	}
	if sim >= 85 {
		return "matched", sim
	}
	return "mismatch", sim
}

func simpleSimilarityScore(ref, got string) int {
	_, sim := VerifyShadowContentMatch("en", ref, got)
	return sim
}

var (
	reYoudaoUL = regexp.MustCompile(`(?is)<ul\s+id=["']translateResult["'][^>]*>(.*?)</ul>`)
	reYoudaoLI = regexp.MustCompile(`(?is)<li[^>]*>(.*?)</li>`)
	reTags     = regexp.MustCompile(`<[^>]+>`)
)

func (a *Analyzer) freeTranslate(ctx context.Context, text, src, dst string) (string, string, error) {
	// Try Google GTX first, then Youdao China-direct
	gCtx, gCancel := context.WithTimeout(ctx, 5*time.Second)
	defer gCancel()
	q := url.Values{}
	q.Set("client", "gtx")
	q.Set("sl", src)
	q.Set("tl", dst)
	q.Add("dt", "t")
	q.Add("dt", "rm")
	q.Set("q", text)
	var raw []any
	if err := a.doJSON(gCtx, http.MethodGet, "https://translate.googleapis.com/translate_a/single?"+q.Encode(), nil, nil, &raw); err == nil && len(raw) > 0 {
		if segs, ok := raw[0].([]any); ok {
			var tr, rm strings.Builder
			for _, s := range segs {
				arr, ok := s.([]any)
				if !ok {
					continue
				}
				if len(arr) > 0 {
					if part, ok := arr[0].(string); ok {
						tr.WriteString(part)
					}
				}
				if len(arr) > 2 && rm.Len() == 0 {
					if r, ok := arr[2].(string); ok {
						rm.WriteString(r)
					}
				}
			}
			if strings.TrimSpace(tr.String()) != "" {
				return strings.TrimSpace(tr.String()), strings.TrimSpace(rm.String()), nil
			}
		}
	}

	// Youdao China-direct fallback
	yCtx, yCancel := context.WithTimeout(ctx, 5*time.Second)
	defer yCancel()
	tp := "AUTO"
	if dst == "ja" {
		tp = "ZH_CN2JA"
	} else if dst == "en" {
		tp = "ZH_CN2EN"
	}
	form := url.Values{}
	form.Set("inputtext", text)
	form.Set("type", tp)
	req, err := http.NewRequestWithContext(yCtx, http.MethodPost, "https://m.youdao.com/translate", strings.NewReader(form.Encode()))
	if err != nil {
		return "", "", err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("User-Agent", "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)")
	resp, err := a.client.Do(req)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if ul := reYoudaoUL.FindSubmatch(body); len(ul) >= 2 {
		var lines []string
		for _, m := range reYoudaoLI.FindAllSubmatch(ul[1], -1) {
			clean := strings.TrimSpace(html.UnescapeString(reTags.ReplaceAllString(string(m[1]), "")))
			if clean != "" {
				lines = append(lines, clean)
			}
		}
		if len(lines) > 0 {
			return strings.Join(lines, "\n"), "", nil
		}
	}
	return "", "", errors.New("免费翻译暂不可用")
}

func stripDataURLPrefix(s string) string {
	if idx := strings.IndexByte(s, ','); idx != -1 && strings.HasPrefix(s, "data:") {
		return s[idx+1:]
	}
	return strings.TrimSpace(s)
}

func hasKana(s string) bool {
	for _, r := range s {
		if r >= 0x3040 && r <= 0x30FF {
			return true
		}
	}
	return false
}

func defaultLang(l string) string {
	if l == "ja" {
		return "ja"
	}
	return "en"
}
