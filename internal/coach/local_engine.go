package coach

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"echotalk/internal/config"
)

type LocalStatus struct {
	Running           bool           `json:"running"`
	BaseURL           string         `json:"baseUrl"`
	Device            string         `json:"device,omitempty"`
	State             string         `json:"state,omitempty"`
	LLMModel          string         `json:"llmModel,omitempty"`
	WhisperModel      string         `json:"whisperModel,omitempty"`
	ASRBackend        string         `json:"asrBackend,omitempty"`
	ASRFallbackReason string         `json:"asrFallbackReason,omitempty"`
	TTSEngine         string         `json:"ttsEngine,omitempty"`
	AcousticEngine    string         `json:"acousticEngine,omitempty"`
	MemoryMB          map[string]any `json:"memoryMb,omitempty"`
	Error             string         `json:"error,omitempty"`
}

type AcousticAnalyzeRequest struct {
	UserAudioBase64 string `json:"userAudioBase64"`
	RefText         string `json:"refText"`
	Lang            string `json:"lang"`
	Accent          string `json:"accent"`
	DrillID         string `json:"drillId,omitempty"`
	Skill           string `json:"skill,omitempty"`
	TargetText      string `json:"targetText,omitempty"`
	RecordingID     string `json:"recordingId,omitempty"`
	DrillCategory   string `json:"drillCategory,omitempty"`
}

type ASRSegment struct {
	Start        float64 `json:"start"`
	End          float64 `json:"end"`
	CharStart    int     `json:"charStart,omitempty"`
	CharEnd      int     `json:"charEnd,omitempty"`
	Text         string  `json:"text"`
	Lang         string  `json:"lang"`
	Source       string  `json:"source,omitempty"`
	BoundaryKind string  `json:"boundaryKind,omitempty"`
	JaCandidate  string  `json:"jaCandidate,omitempty"`
	ZhCandidate  string  `json:"zhCandidate,omitempty"`
	Uncertain    bool    `json:"uncertain"`
	Scorable     bool    `json:"scorable"`
}

type localASRSegment = ASRSegment

type localASRResponse struct {
	OK                 bool              `json:"ok"`
	VerbatimTranscript string            `json:"verbatimTranscript"`
	DetectedLang       string            `json:"detectedLang"`
	ASRBackend         string            `json:"asrBackend,omitempty"`
	ASRFallbackReason  string            `json:"asrFallbackReason,omitempty"`
	HasChineseBridge   bool              `json:"hasChineseBridge"`
	Segments           []localASRSegment `json:"segments"`
	LatencyMs          int64             `json:"latencyMs"`
	Error              string            `json:"error"`
}

// ValidateLoopbackBaseURL enforces that local inference traffic ONLY ever talks to localhost/127.0.0.1/::1.
func ValidateLoopbackBaseURL(raw string) (string, error) {
	s := strings.TrimRight(strings.TrimSpace(raw), "/")
	if s == "" {
		return "http://127.0.0.1:3891", nil
	}
	u, err := url.Parse(s)
	if err != nil {
		return "", fmt.Errorf("本地引擎地址格式错误: %w", err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("本地引擎地址仅允许 http/https 协议: %s", u.Scheme)
	}
	host := strings.ToLower(strings.TrimSpace(u.Hostname()))
	if host != "localhost" {
		ip := net.ParseIP(host)
		if ip == nil || !ip.IsLoopback() {
			return "", fmt.Errorf("安全与严格离线策略限制：本地引擎地址仅允许本机回环地址 (127.0.0.1 / localhost / ::1)，已拒绝 %q", host)
		}
	}
	return s, nil
}

func localBaseURL(lCfg config.LocalConfig) (string, error) {
	return ValidateLoopbackBaseURL(lCfg.BaseURL)
}

// localHTTPClient talks strictly to localhost with NO proxy and NO redirects!
func localHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout: timeout,
		Transport: &http.Transport{
			Proxy: nil,
		},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func (a *Analyzer) doLocalJSON(ctx context.Context, method, endpoint string, body any, timeout time.Duration, out any) error {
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
	req.Header.Set("Content-Type", "application/json")
	resp, err := localHTTPClient(timeout).Do(req)
	if err != nil {
		return fmt.Errorf("本地离线引擎未连接 (%s): %w", endpoint, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		snippet := strings.TrimSpace(string(data))
		if len(snippet) > 220 {
			snippet = snippet[:220]
		}
		return fmt.Errorf("本地引擎返回 HTTP %d: %s", resp.StatusCode, snippet)
	}
	return json.Unmarshal(data, out)
}

func (a *Analyzer) CheckLocalStatus(ctx context.Context, lCfg config.LocalConfig) LocalStatus {
	var st LocalStatus
	base, err := localBaseURL(lCfg)
	if err != nil {
		st.Running = false
		st.Error = err.Error()
		return st
	}
	st.BaseURL = base
	if err := a.doLocalJSON(ctx, http.MethodGet, base+"/health", nil, 3*time.Second, &st); err != nil {
		st.Running = false
		st.Error = err.Error()
		return st
	}
	st.Running = true
	st.BaseURL = base
	return st
}

func (a *Analyzer) callLocalChatJSON(ctx context.Context, lCfg config.LocalConfig, task, sysMsg, prompt string, temp float64, maxTokens int, out any) (string, error) {
	base, err := localBaseURL(lCfg)
	if err != nil {
		return "", err
	}
	payload := map[string]any{
		"task":         task,
		"model":        lCfg.LLMModel,
		"systemPrompt": sysMsg,
		"prompt":       prompt,
		"temperature":  temp,
		"maxTokens":    maxTokens,
	}
	var resp struct {
		OK     bool   `json:"ok"`
		Text   string `json:"text"`
		Model  string `json:"model"`
		Error  string `json:"error"`
	}
	if err := a.doLocalJSON(ctx, http.MethodPost, base+"/chat/json", payload, 90*time.Second, &resp); err != nil {
		return "", err
	}
	if !resp.OK {
		return "", errors.New(resp.Error)
	}
	if err := json.Unmarshal(extractJSONObject(resp.Text), out); err != nil {
		// Retry once deterministically (temp=0.0) if 4B quantized model emitted truncated/malformed JSON
		payload["temperature"] = 0.0
		payload["systemPrompt"] = sysMsg + " Output ONLY a single compact valid JSON object starting with { and ending with }. No prose."
		if err2 := a.doLocalJSON(ctx, http.MethodPost, base+"/chat/json", payload, 90*time.Second, &resp); err2 == nil && resp.OK {
			if err3 := json.Unmarshal(extractJSONObject(resp.Text), out); err3 == nil {
				m := resp.Model
				if m == "" {
					m = lCfg.LLMModel
				}
				return "local:" + m, nil
			}
		}
		return "", fmt.Errorf("本地模型 JSON 解析失败: %w", err)
	}
	m := resp.Model
	if m == "" {
		m = lCfg.LLMModel
	}
	return "local:" + m, nil
}

// AnalyzeAcoustic sends user audio (+ optional reference text for TTS reference synthesis)
// to the local Praat F0/duration/quality acoustic analyzer. Works in BOTH offline and cloud modes!
func (a *Analyzer) AnalyzeAcoustic(ctx context.Context, req AcousticAnalyzeRequest, cfg config.Settings) (AcousticReport, error) {
	if strings.TrimSpace(req.UserAudioBase64) == "" {
		return AcousticReport{}, errors.New("缺少用户录音音频")
	}
	base, err := localBaseURL(cfg.Local)
	if err != nil {
		return AcousticReport{}, err
	}
	accent := req.Accent
	if accent == "" {
		accent = cfg.EnglishAccent
	}
	payload := map[string]any{
		"audioBase64":   stripDataURLPrefix(req.UserAudioBase64),
		"refText":       strings.TrimSpace(req.RefText),
		"lang":          defaultLang(req.Lang),
		"accent":        accent,
		"drillCategory": strings.TrimSpace(req.DrillCategory),
	}
	var resp struct {
		OK     bool           `json:"ok"`
		Report AcousticReport `json:"report"`
		Error  string         `json:"error"`
	}
	if err := a.doLocalJSON(ctx, http.MethodPost, base+"/acoustic/analyze", payload, 25*time.Second, &resp); err != nil {
		return AcousticReport{}, err
	}
	if !resp.OK {
		return AcousticReport{}, errors.New(resp.Error)
	}
	return resp.Report, nil
}

func (a *Analyzer) analyzeWithLocal(ctx context.Context, req TurnRequest, cfg config.Settings, hasAudio bool) (TurnResponse, error) {
	base, err := localBaseURL(cfg.Local)
	if err != nil {
		return TurnResponse{}, err
	}
	verbatim := ""
	if !hasAudio {
		// Pure text turn (no audio): use user-typed text
		verbatim = strings.TrimSpace(req.Transcript)
	}
	var asrSegs []localASRSegment
	var acoustic *AcousticReport

	if hasAudio {
		// 1. Obtain authoritative server-side ASR (NEVER trust arbitrary browser-supplied transcript strings as audio evidence!).
		//    In Local Live mode (`CoachOnly && LiveTurnID != ""`), reuse the exact single ASR result cached by /ws/live
		//    under that server-generated turnId so each Live turn runs ASR ONLY ONCE!
		var asrResp localASRResponse
		reusedLiveASR := false
		if req.CoachOnly && strings.TrimSpace(req.LiveTurnID) != "" {
			if err := a.doLocalJSON(ctx, http.MethodGet, base+"/asr/live-turn/"+url.PathEscape(strings.TrimSpace(req.LiveTurnID)), nil, 5*time.Second, &asrResp); err == nil && asrResp.OK {
				reusedLiveASR = true
			}
		}
		if !reusedLiveASR {
			if err := a.doLocalJSON(ctx, http.MethodPost, base+"/asr", map[string]any{
				"audioBase64":  stripDataURLPrefix(req.AudioBase64),
				"targetLang":   req.TargetLang,
				"whisperModel": cfg.Local.WhisperModel,
			}, 45*time.Second, &asrResp); err != nil {
				return TurnResponse{}, fmt.Errorf("本地离线语音识别失败（请确认已启动 local-engine）：%w", err)
			}
		}
		verbatim = strings.TrimSpace(asrResp.VerbatimTranscript)
		asrSegs = asrResp.Segments

		// 2. Run real objective Praat acoustic measurement on the independent unboosted measurement WAV (CPU F0/duration/SNR)
		if rep, err := a.AnalyzeAcoustic(ctx, AcousticAnalyzeRequest{
			UserAudioBase64: req.AudioBase64,
			Lang:            req.TargetLang,
			Accent:          cfg.EnglishAccent,
		}, cfg); err == nil && rep.Available {
			acoustic = &rep
		}
	}

	if verbatim == "" {
		return TurnResponse{}, errors.New("未识别到清晰语音，请靠近麦克风重试")
	}

	// Build grounded prompt combining verbatim transcript + objective L3 acoustic measurements (never hallucinate!)
	reqCopy := req
	reqCopy.Transcript = verbatim
	prompt := buildCoachPrompt(reqCopy, false)

	var evidenceBuf strings.Builder
	evidenceBuf.WriteString("\n\n[LOCAL OBJECTIVE EVIDENCE — STRICTLY GROUND YOUR FEEDBACK IN THIS DATA]\n")
	evidenceBuf.WriteString(fmt.Sprintf("- Verbatim ASR transcript (preserve any mixed Chinese): %q\n", verbatim))
	if len(asrSegs) > 0 {
		for _, s := range asrSegs {
			var flags []string
			if !s.Scorable || s.Uncertain || s.Lang == "zh" || s.Lang == "uncertain" || s.Lang == "mixed" {
				flags = append(flags, "NON-SCORABLE (code-switch or uncertain — DO NOT critique pronunciation here; only help with phrasing/vocabulary)")
			} else {
				flags = append(flags, "scorable_target_lang")
			}
			if s.Source != "" {
				flags = append(flags, "src="+s.Source)
			}
			if s.BoundaryKind != "" {
				flags = append(flags, "window="+s.BoundaryKind+"(approx_not_phoneme_aligned)")
			}
			if s.ZhCandidate != "" && s.ZhCandidate != s.Text {
				flags = append(flags, fmt.Sprintf("zhProbe=%q", s.ZhCandidate))
			}
			evidenceBuf.WriteString(fmt.Sprintf("  * %.2f-%.2fs [%s]: %q [%s]\n", s.Start, s.End, s.Lang, s.Text, strings.Join(flags, ", ")))
		}
	}
	if acoustic != nil && acoustic.Available {
		evidenceBuf.WriteString(fmt.Sprintf("- Praat Acoustic Measurement (L3): duration=%dms, voicedRatio=%.2f, medianF0=%.1fHz, pitchRange=%.1f semitones, snr=%.1fdB, clipped=%v, verdict=%s\n",
			acoustic.DurationMs, acoustic.Quality.VoicedRatio, acoustic.MedianF0Hz, acoustic.PitchRangeSt, acoustic.Quality.SnrDB, acoustic.Quality.Clipped, acoustic.Verdict))
		if len(acoustic.Observations) > 0 {
			evidenceBuf.WriteString("- Acoustic observations: " + strings.Join(acoustic.Observations, " | ") + "\n")
		}
		evidenceBuf.WriteString("RULE: Since you did NOT hear raw phoneme formants directly, do NOT invent fake phoneme errors or a numeric percentage score (leave pronunciationScore=0 unless acoustic evidence supports an observation). Comment ONLY on measurable rhythm/pitch range/duration from the acoustic evidence plus phrasing, nuance, and code-switching!\n")
	}
	prompt += evidenceBuf.String()

	var out TurnResponse
	engine, err := a.callLocalChatJSON(ctx, cfg.Local, "coach", "You are EchoTalk's Wise Language Mentor. Return strictly valid JSON.", prompt, 0.3, 1400, &out)
	if err != nil {
		return TurnResponse{}, err
	}

	out.VerbatimTranscript = verbatim
	if strings.TrimSpace(out.UserHeard) == "" {
		out.UserHeard = verbatim
	}
	if out.DetectedTargetLang == "" {
		out.DetectedTargetLang = defaultLang(req.TargetLang)
	}
	out.EngineUsed = engine
	out.Acoustic = acoustic
	out.LanguageSegments = asrSegs
	// P0-3: Programmatically enforce non-scorable / uncertain segment boundaries in Go!
	// Any pronunciation critique targeting a Chinese or uncertain code-switch region (and absent from scorable target spans) is stripped.
	if len(asrSegs) > 0 && len(out.PronunciationIssues) > 0 {
		filtered := make([]PronunciationIssue, 0, len(out.PronunciationIssues))
		for _, iss := range out.PronunciationIssues {
			w := strings.TrimSpace(iss.Word)
			if w == "" {
				continue
			}
			inScorable := false
			inNonScorable := false
			for _, seg := range asrSegs {
				if strings.Contains(seg.Text, w) || (seg.JaCandidate != "" && strings.Contains(seg.JaCandidate, w)) || (seg.ZhCandidate != "" && strings.Contains(seg.ZhCandidate, w)) {
					if seg.Scorable && !seg.Uncertain && seg.Lang != "zh" && seg.Lang != "uncertain" && seg.Lang != "mixed" {
						inScorable = true
					} else {
						inNonScorable = true
					}
				}
			}
			if inNonScorable && !inScorable {
				continue
			}
			filtered = append(filtered, iss)
		}
		out.PronunciationIssues = filtered
	}
	// Claim-level evidence binding (Phase 2.5.1 P0-3):
	// Local Qwen3 is a TEXT-ONLY LLM — it NEVER heard raw phoneme formants!
	// Any PronunciationIssues it proposes are at most L1 ASR-transcript hypotheses and MUST NEVER be recorded as L2/L3 weaknesses!
	for i := range out.PronunciationIssues {
		out.PronunciationIssues[i].EvidenceLevel = "L1"
	}

	// Honest scoring: local text+Praat pipeline never fabricates arbitrary % scores
	out.PronunciationScore = 0
	out.AccuracyScore = 0
	out.FluencyScore = 0
	out.IntonationScore = 0
	if acoustic != nil && acoustic.Available {
		out.AudioAnalyzed = true
		if acoustic.Verdict == "clear" || acoustic.Verdict == "review_suggested" {
			out.EvidenceLevel = "L3"
			out.EvidenceLabel = "L3 本地声学对照测量 (Praat F0/时长)"
			out.PronunciationStatus = acoustic.Verdict
		} else {
			// Free conversation has no reference audio (verdict == insufficient_evidence):
			// F0/duration curve is L3 telemetry visualization, while turn diagnosis is L1 (NEVER L3 pronunciation verdict!)
			out.EvidenceLevel = "L1"
			out.EvidenceLabel = "L1 本地转写剖析 + F0 声学可视化（无示范对齐，不记发音弱项）"
			out.PronunciationStatus = "insufficient_evidence"
		}
		if strings.TrimSpace(out.PronunciationSummary) == "" && len(acoustic.Observations) > 0 {
			out.PronunciationSummary = strings.Join(acoustic.Observations, "；")
		}
	} else {
		out.AudioAnalyzed = false
		if hasAudio {
			out.EvidenceLevel = "L1"
			out.EvidenceLabel = "L1 本地离线混说转写 + 智者表达剖析"
		} else {
			out.EvidenceLevel = "L0"
			out.EvidenceLabel = "L0 本地文本表达剖析（未做声学评测）"
		}
		out.PronunciationStatus = "none"
	}
	return out, nil
}

func (a *Analyzer) evaluateShadowingLocal(ctx context.Context, req ShadowRequest, cfg config.Settings, hasAudio bool) (ShadowResponse, error) {
	if !hasAudio {
		return ShadowResponse{
			Score:         0,
			EvidenceLevel: "L0",
			EvidenceLabel: "L0 缺少录音",
			Feedback:      "请先点击录音并朗读参考句。",
			EngineUsed:    "local",
		}, nil
	}
	base, err := localBaseURL(cfg.Local)
	if err != nil {
		return ShadowResponse{}, err
	}
	// 1. Acoustic F0 + duration comparison against synthesized native reference audio!
	rep, err := a.AnalyzeAcoustic(ctx, AcousticAnalyzeRequest{
		UserAudioBase64: req.AudioBase64,
		RefText:         req.TargetSentence,
		Lang:            req.TargetLang,
		Accent:          cfg.EnglishAccent,
	}, cfg)
	if err != nil {
		return ShadowResponse{}, fmt.Errorf("本地声学对比失败（请确认已启动 local-engine）：%w", err)
	}

	// 2. Local Whisper verbatim check (STRICTLY from actual audio ASR — never fall back to untrusted client transcript!)
	heard := ""
	var asrResp localASRResponse
	if aErr := a.doLocalJSON(ctx, http.MethodPost, base+"/asr", map[string]any{
		"audioBase64":  stripDataURLPrefix(req.AudioBase64),
		"targetLang":   req.TargetLang,
		"whisperModel": cfg.Local.WhisperModel,
	}, 30*time.Second, &asrResp); aErr == nil {
		heard = strings.TrimSpace(asrResp.VerbatimTranscript)
	}

	contentStatus, _ := VerifyShadowContentMatchWithReading(req.TargetLang, req.TargetSentence, req.TargetReading, heard)
	prosodyStatus := rep.Verdict
	if !rep.Quality.OK {
		prosodyStatus = "insufficient_evidence"
	}
	phonemeStatus := "not_evaluated"
	passed := contentStatus == "matched" && prosodyStatus == "clear" && rep.Quality.OK

	fb := "已完成本地 Praat 声学曲线（F0 走势 + 时长）对比。"
	if len(rep.Observations) > 0 {
		fb = strings.Join(rep.Observations, " ")
	}
	switch contentStatus {
	case "insufficient_evidence":
		fb = "朗读内容未能清晰识别（证据不足），暂不判定跟读通过。" + " " + fb
	case "mismatch":
		fb = fmt.Sprintf("朗读内容一致性未通过：识别为「%s」，与目标「%s」不一致（音高与节奏仅作参考，目标音素暂未自动评测）。", heard, req.TargetSentence) + " " + fb
	}
	return ShadowResponse{
		Score:         0, // Honest L3 evidence: show objective acoustic curves & 3-dimension status rather than uncalibrated %
		Passed:        passed,
		AudioAnalyzed: true,
		EvidenceLevel: "L3",
		EvidenceLabel: "L3 本地声学韵律 + L1 内容一致性核验（音素暂未自动评测）",
		ContentStatus: contentStatus,
		ProsodyStatus: prosodyStatus,
		PhonemeStatus: phonemeStatus,
		HeardAs:       heard,
		Feedback:      fb,
		Issues:        []PronunciationIssue{},
		Acoustic:      &rep,
		EngineUsed:    "local:praat+whisper",
	}, nil
}
