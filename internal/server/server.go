package server

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"echotalk/internal/coach"
	"echotalk/internal/config"
	"echotalk/internal/live"
	"echotalk/internal/platform"
	"echotalk/internal/profile"
	"echotalk/internal/reflection"
	"echotalk/internal/vocab"
)

//go:embed ui/*
var uiFS embed.FS

type verifiedAcousticEval struct {
	ID            string
	DrillID       string
	Skill         string
	Lang          string
	Category      string
	TargetText    string
	RecordingID   string
	Verdict       string // clear | review_suggested | insufficient_evidence
	QualityOK     bool
	PhonemeStatus string // not_evaluated | prosody_only
	CreatedAt     int64
}

type Server struct {
	cfgStore        *config.Store
	vocabStore      *vocab.Store
	reflectionStore *reflection.Store
	profileStore    *profile.Store
	analyzer        *coach.Analyzer
	tts             *coach.TTSService
	liveRelay       *live.Relay
	evalMu          sync.Mutex
	verifiedEvals   map[string]verifiedAcousticEval
}

func New(cfgStore *config.Store, vocabStore *vocab.Store, reflectionStore *reflection.Store, profileStore *profile.Store, analyzer *coach.Analyzer, tts *coach.TTSService, liveRelay *live.Relay) *Server {
	return &Server{
		cfgStore:        cfgStore,
		vocabStore:      vocabStore,
		reflectionStore: reflectionStore,
		profileStore:    profileStore,
		analyzer:        analyzer,
		tts:             tts,
		liveRelay:       liveRelay,
		verifiedEvals:   make(map[string]verifiedAcousticEval),
	}
}

func (s *Server) registerVerifiedEval(req coach.AcousticAnalyzeRequest, rep *coach.AcousticReport) string {
	if rep == nil || !rep.Available {
		return ""
	}
	id := fmt.Sprintf("eval_%d", time.Now().UnixNano())
	rep.EvaluationID = id
	targetText := strings.TrimSpace(req.TargetText)
	if targetText == "" {
		targetText = strings.TrimSpace(req.RefText)
	}
	s.evalMu.Lock()
	defer s.evalMu.Unlock()
	if len(s.verifiedEvals) > 500 {
		cutoff := time.Now().Add(-2 * time.Hour).UnixMilli()
		for k, v := range s.verifiedEvals {
			if v.CreatedAt < cutoff {
				delete(s.verifiedEvals, k)
			}
		}
	}
	s.verifiedEvals[id] = verifiedAcousticEval{
		ID:            id,
		DrillID:       strings.TrimSpace(req.DrillID),
		Skill:         strings.TrimSpace(req.Skill),
		Lang:          strings.TrimSpace(req.Lang),
		Category:      strings.TrimSpace(req.DrillCategory),
		TargetText:    targetText,
		RecordingID:   strings.TrimSpace(req.RecordingID),
		Verdict:       rep.Verdict,
		QualityOK:     rep.Quality.OK,
		PhonemeStatus: rep.PhonemeStatus,
		CreatedAt:     time.Now().UnixMilli(),
	}
	return id
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]any{"ok": false, "error": msg})
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	sub, _ := fs.Sub(uiFS, "ui")
	mux.Handle("/", http.FileServer(http.FS(sub)))

	mux.Handle("/ws/live", s.liveRelay)
	mux.HandleFunc("/api/settings", s.handleSettings)
	mux.HandleFunc("/api/settings/offline", s.handleSettingsOffline)
	mux.HandleFunc("/api/settings/preferences", s.handleSettingsPreferences)
	mux.HandleFunc("/api/scenarios", s.handleScenarios)
	mux.HandleFunc("/api/drills", s.handleDrills)
	mux.HandleFunc("/api/local/status", s.handleLocalStatus)
	mux.HandleFunc("/api/acoustic/analyze", s.handleAcousticAnalyze)
	mux.HandleFunc("/api/profile", s.handleProfile)
	mux.HandleFunc("/api/profile/reformulate", s.handleProfileReformulate)
	mux.HandleFunc("/api/profile/drill", s.handleProfileDrill)
	mux.HandleFunc("/api/profile/review", s.handleProfileReview)
	mux.HandleFunc("/api/models/gemini", s.handleListGeminiModels)
	mux.HandleFunc("/api/coach/turn", s.handleCoachTurn)
	mux.HandleFunc("/api/coach/shadow", s.handleShadow)
	mux.HandleFunc("/api/coach/reflect", s.handleReflect)
	mux.HandleFunc("/api/coach/annotate", s.handleAnnotate)
	mux.HandleFunc("/api/coach/lookup", s.handleLookup)
	mux.HandleFunc("/api/reflections", s.handleReflections)
	mux.HandleFunc("/api/reflections/export", s.handleReflectionExport)
	mux.HandleFunc("/api/tts", s.handleTTS)
	mux.HandleFunc("/api/test-engine", s.handleTestEngine)
	mux.HandleFunc("/api/vocab", s.handleVocab)
	mux.HandleFunc("/api/vocab/export", s.handleVocabExport)
	return mux
}

func (s *Server) handleSettings(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		cfg := s.cfgStore.Get()
		localReady := cfg.OfflineStrict || cfg.Engine == "local"
		ready := localReady || strings.TrimSpace(cfg.Gemini.APIKey) != "" || strings.TrimSpace(cfg.OpenAI.APIKey) != ""
		if r.URL.Query().Get("redact") == "1" {
			cfg.Gemini.APIKey = ""
			cfg.OpenAI.APIKey = ""
			cfg.DeepSeek.APIKey = ""
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":            true,
			"settings":      cfg,
			"dataDir":       s.cfgStore.DataDir(),
			"detectedProxy": platform.DetectSystemProxy(),
			"liveReady":     ready,
		})
	case http.MethodPost, http.MethodPut:
		var rawBody map[string]any
		data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<20))
		if err != nil || json.Unmarshal(data, &rawBody) != nil {
			writeErr(w, http.StatusBadRequest, "设置格式错误")
			return
		}
		var next config.Settings
		if err := json.Unmarshal(data, &next); err != nil {
			writeErr(w, http.StatusBadRequest, "设置格式错误")
			return
		}
		confirmExitOffline, _ := rawBody["confirmExitOffline"].(bool)
		if strings.TrimSpace(next.Local.BaseURL) != "" {
			if _, err := coach.ValidateLoopbackBaseURL(next.Local.BaseURL); err != nil {
				writeErr(w, http.StatusBadRequest, err.Error())
				return
			}
		}
		wasOffline := s.cfgStore.Get().OfflineStrict
		saved, err := s.cfgStore.SaveGuarded(next, confirmExitOffline)
		if err != nil {
			if errors.Is(err, config.ErrStaleOfflineDowngrade) {
				cur := s.cfgStore.Get()
				writeJSON(w, http.StatusConflict, map[string]any{
					"ok":                    false,
					"staleOfflineProtected": true,
					"error":                 "另一个标签页已启用「🛡 严格纯离线模式」，旧页面配置不能静默关闭离线保护；如需退出离线请显式点击退出离线按钮",
					"settings":              cur,
					"liveReady":             true,
				})
				return
			}
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		if !wasOffline && saved.OfflineStrict && s.liveRelay != nil {
			s.liveRelay.CloseCloudSessions("已切入严格纯离线模式，已有云端实时连接已自动关闭")
		}
		localReady := saved.OfflineStrict || saved.Engine == "local"
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":        true,
			"settings":  saved,
			"liveReady": localReady || strings.TrimSpace(saved.Gemini.APIKey) != "" || strings.TrimSpace(saved.OpenAI.APIKey) != "",
		})
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

// handleSettingsOffline atomically toggles OfflineStrict without clobbering or accepting stale preferences,
// and actively terminates all open cloud WebSocket connections on the server when entering offline mode.
func (s *Server) handleSettingsOffline(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		OfflineStrict      bool `json:"offlineStrict"`
		ConfirmExitOffline bool `json:"confirmExitOffline"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	saved, err := s.cfgStore.SetOfflineStrict(req.OfflineStrict, req.ConfirmExitOffline)
	if err != nil {
		if errors.Is(err, config.ErrStaleOfflineDowngrade) {
			writeErr(w, http.StatusConflict, "退出严格纯离线模式需要显式确认（confirmExitOffline=true）")
			return
		}
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	closedCloud := 0
	if saved.OfflineStrict && s.liveRelay != nil {
		closedCloud = s.liveRelay.CloseCloudSessions("已切入严格纯离线模式，已有云端实时连接已自动关闭")
	}
	localReady := saved.OfflineStrict || saved.Engine == "local"
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":                  true,
		"settings":            saved,
		"closedCloudSessions": closedCloud,
		"liveReady":           localReady || strings.TrimSpace(saved.Gemini.APIKey) != "" || strings.TrimSpace(saved.OpenAI.APIKey) != "",
	})
}

// handleSettingsPreferences updates lightweight UI learning preferences (level, targetLang, mode, etc.)
// WITHOUT ever overwriting OfflineStrict, Engine, or API credentials across tabs!
func (s *Server) handleSettingsPreferences(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPatch && r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var patch config.PreferencesPatch
	if err := json.NewDecoder(r.Body).Decode(&patch); err != nil {
		writeErr(w, http.StatusBadRequest, "偏好格式错误")
		return
	}
	saved, err := s.cfgStore.UpdatePreferences(patch)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	localReady := saved.OfflineStrict || saved.Engine == "local"
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":        true,
		"settings":  saved,
		"liveReady": localReady || strings.TrimSpace(saved.Gemini.APIKey) != "" || strings.TrimSpace(saved.OpenAI.APIKey) != "",
	})
}

func (s *Server) handleScenarios(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "scenarios": coach.Scenarios})
}

func (s *Server) handleDrills(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "drills": coach.AcousticDrills})
}

func (s *Server) handleLocalStatus(w http.ResponseWriter, r *http.Request) {
	cfg := s.cfgStore.Get()
	ctx, cancel := context.WithTimeout(r.Context(), 4*time.Second)
	defer cancel()
	st := s.analyzer.CheckLocalStatus(ctx, cfg.Local)
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "status": st})
}

func (s *Server) handleAcousticAnalyze(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req coach.AcousticAnalyzeRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<20)).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "音频参数错误")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 25*time.Second)
	defer cancel()
	rep, err := s.analyzer.AnalyzeAcoustic(ctx, req, s.cfgStore.Get())
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	s.registerVerifiedEval(req, &rep)
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "report": rep})
}

func (s *Server) handleProfile(w http.ResponseWriter, r *http.Request) {
	if s.profileStore == nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "profile": profile.Data{}})
		return
	}
	switch r.Method {
	case http.MethodGet:
		lang := r.URL.Query().Get("lang")
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":            true,
			"profile":       s.profileStore.Snapshot(),
			"compactMemory": s.profileStore.BuildCompactMemoryPrompt(lang),
		})
	case http.MethodDelete:
		kind := r.URL.Query().Get("kind")
		id := r.URL.Query().Get("id")
		removed := s.profileStore.DeleteItem(kind, id)
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "removed": removed})
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (s *Server) handleProfileReformulate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		Lang             string `json:"lang"`
		Target           string `json:"target"`
		SpokenTranscript string `json:"spokenTranscript"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	matched := false
	if s.profileStore != nil {
		matched = s.profileStore.MarkReformulated(req.Lang, req.Target, req.SpokenTranscript)
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "reformulated": matched})
}

// handleProfileDrill strictly separates listening discrimination from speaking evidence,
// verifies speaking evaluationId on the server, never trusts frontend booleans, and enforces idempotency!
func (s *Server) handleProfileDrill(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		DrillID        string `json:"drillId"`
		RecordingID    string `json:"recordingId"`
		Lang           string `json:"lang"`
		Skill          string `json:"skill"`
		Example        string `json:"example"`
		QuizID         string `json:"quizId"`
		ListeningTotal int    `json:"listeningTotal"`
		ListeningRight int    `json:"listeningRight"`
		EvaluationID   string `json:"evaluationId"`
		SpeakingStatus string `json:"speakingStatus"` // not_attempted | insufficient_evidence | review_suggested | clear
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	if s.profileStore == nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}

	recordedListening := false
	if req.ListeningTotal > 0 {
		recordedListening = s.profileStore.RecordListeningDrill(req.QuizID, req.ListeningTotal, req.ListeningRight)
	}

	recordedSpeaking := false
	duplicateSpeaking := false
	speakingReason := ""

	switch {
	case req.SpeakingStatus == "" || req.SpeakingStatus == "not_attempted":
		speakingReason = "未进行开口录音，未写入发音档案"
	case req.SpeakingStatus == "insufficient_evidence":
		speakingReason = "本次录音证据不足，禁止写入发音弱项"
	case strings.TrimSpace(req.EvaluationID) == "":
		speakingReason = "缺少后端核验的声学评测 ID，禁止写入发音档案"
	default:
		s.evalMu.Lock()
		ev, ok := s.verifiedEvals[req.EvaluationID]
		s.evalMu.Unlock()
		mismatch := false
		if ok {
			if strings.TrimSpace(ev.Lang) != "" && strings.TrimSpace(req.Lang) != "" && !strings.EqualFold(strings.TrimSpace(ev.Lang), strings.TrimSpace(req.Lang)) {
				mismatch = true
			}
			if (ev.DrillID != "" || strings.TrimSpace(req.DrillID) != "") && strings.TrimSpace(ev.DrillID) != strings.TrimSpace(req.DrillID) {
				mismatch = true
			}
			if ev.Skill != "" && strings.TrimSpace(req.Skill) != "" && !strings.EqualFold(strings.TrimSpace(ev.Skill), strings.TrimSpace(req.Skill)) {
				mismatch = true
			}
			if ev.TargetText != "" && strings.TrimSpace(req.Example) != "" && !strings.EqualFold(strings.TrimSpace(ev.TargetText), strings.TrimSpace(req.Example)) {
				mismatch = true
			}
			if (ev.RecordingID != "" || strings.TrimSpace(req.RecordingID) != "") && strings.TrimSpace(ev.RecordingID) != strings.TrimSpace(req.RecordingID) {
				mismatch = true
			}
		}
		if !ok {
			speakingReason = "声学评测 ID 无效或已过期，未写入发音档案"
		} else if mismatch {
			speakingReason = "声学评测结果与当前训练项目/目标词不匹配（已拦截跨项异步误记）"
		} else if !ev.QualityOK || ev.Verdict == "insufficient_evidence" {
			speakingReason = "后端核验结果为证据不足，未写入发音档案"
		} else if ev.PhonemeStatus == "not_evaluated" {
			speakingReason = "该专项属于频谱/共振峰音素对比（当前 L3 引擎仅测 F0 走势与时长，暂不自动写入音素弱项）"
		} else {
			recordedSpeaking, duplicateSpeaking = s.profileStore.RecordVerifiedSpeakingDrill(req.Lang, req.Skill, req.Example, ev.ID, ev.Verdict)
			if duplicateSpeaking {
				speakingReason = "该次声学评测已记录过（幂等防重复计数）"
			}
		}
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"ok":                true,
		"recordedListening": recordedListening,
		"recordedSpeaking":  recordedSpeaking,
		"duplicateSpeaking": duplicateSpeaking,
		"speakingReason":    speakingReason,
	})
}

func (s *Server) handleProfileReview(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		ID     string `json:"id"`
		Action string `json:"action"` // confirm | delete
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	ok := false
	if s.profileStore != nil {
		ok = s.profileStore.ReviewLegacySkill(req.ID, req.Action)
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": ok})
}

func (s *Server) handleListGeminiModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	if s.cfgStore.Get().OfflineStrict {
		writeErr(w, http.StatusForbidden, "当前处于「🛡 严格纯离线模式」，已禁止访问外部云端模型接口")
		return
	}
	var req struct {
		APIKey   string `json:"apiKey"`
		ProxyURL string `json:"proxyUrl"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	apiKey := strings.TrimSpace(req.APIKey)
	if apiKey == "" {
		apiKey = strings.TrimSpace(s.cfgStore.Get().Gemini.APIKey)
	}
	if apiKey == "" {
		writeErr(w, http.StatusBadRequest, "请先填写 Gemini API Key，再点击拉取账号可用模型列表")
		return
	}

	proxyOverride := strings.TrimSpace(req.ProxyURL)
	client := &http.Client{
		Timeout: 15 * time.Second,
		Transport: &http.Transport{
			Proxy: platform.ProxyFunc(func() string {
				if proxyOverride != "" {
					return proxyOverride
				}
				return s.cfgStore.Get().ProxyURL
			}),
		},
	}

	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
	defer cancel()
	endpoint := "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100&key=" + apiKey
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "拉取模型列表失败："+err.Error())
		return
	}
	defer resp.Body.Close()

	var payload struct {
		Models []struct {
			Name                       string   `json:"name"`
			DisplayName                string   `json:"displayName"`
			SupportedGenerationMethods []string `json:"supportedGenerationMethods"`
		} `json:"models"`
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		writeErr(w, http.StatusBadGateway, "解析 Google 返回失败")
		return
	}
	if payload.Error != nil && payload.Error.Message != "" {
		writeErr(w, http.StatusBadRequest, payload.Error.Message)
		return
	}

	type modelItem struct {
		ID          string `json:"id"`
		DisplayName string `json:"displayName"`
	}
	var liveModels, coachModels []modelItem
	for _, m := range payload.Models {
		id := strings.TrimPrefix(m.Name, "models/")
		low := strings.ToLower(id)
		if !strings.Contains(low, "gemini") {
			continue
		}
		// Exclude image-gen, embedding, robotics, pure-STT, pure-translate, and computer-use models
		if strings.Contains(low, "embedding") ||
			strings.Contains(low, "aqa") ||
			strings.Contains(low, "imagen") ||
			strings.Contains(low, "veo") ||
			strings.Contains(low, "image") ||
			strings.Contains(low, "nano-banana") ||
			strings.Contains(low, "robotics") ||
			strings.Contains(low, "computer-use") ||
			strings.Contains(low, "transcribe") ||
			strings.Contains(low, "live-translate") {
			continue
		}
		supportsBidi := false
		supportsGen := false
		for _, meth := range m.SupportedGenerationMethods {
			if strings.EqualFold(meth, "bidiGenerateContent") {
				supportsBidi = true
			}
			if strings.EqualFold(meth, "generateContent") {
				supportsGen = true
			}
		}
		item := modelItem{ID: id, DisplayName: m.DisplayName}
		if supportsBidi && !strings.Contains(low, "extended-thinking") {
			liveModels = append(liveModels, item)
		}
		if supportsGen && !strings.Contains(low, "-tts") && !strings.Contains(low, "omni") {
			coachModels = append(coachModels, item)
		}
	}

	// Sort newest / best conversational & pronunciation-coach models first
	modelRank := func(id string) int {
		l := strings.ToLower(id)
		score := 0
		switch {
		case l == "gemini-4-live":
			score += 600
		case l == "gemini-3.8-live":
			score += 550
		case strings.Contains(l, "gemini-4"):
			score += 450
		case strings.Contains(l, "gemini-3.8"):
			score += 420
		case strings.Contains(l, "gemini-3."):
			score += 380
		case strings.Contains(l, "gemini-3"):
			score += 340
		case strings.Contains(l, "gemini-2.5"):
			score += 260
		default:
			score += 120
		}
		if strings.Contains(l, "neon") || strings.Contains(l, "flash") {
			score += 25
		} else if strings.Contains(l, "pro") || strings.Contains(l, "carbon") {
			score += 20
		}
		if strings.Contains(l, "lite") || strings.Contains(l, "customtools") {
			score -= 20
		}
		return score
	}
	sortModels := func(list []modelItem) {
		sort.SliceStable(list, func(i, j int) bool {
			ri, rj := modelRank(list[i].ID), modelRank(list[j].ID)
			if ri != rj {
				return ri > rj
			}
			return list[i].ID > list[j].ID
		})
	}
	sortModels(liveModels)
	sortModels(coachModels)

	writeJSON(w, http.StatusOK, map[string]any{
		"ok":          true,
		"liveModels":  liveModels,
		"coachModels": coachModels,
	})
}

func (s *Server) handleCoachTurn(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req coach.TurnRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<20)).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "请求数据过大或格式错误")
		return
	}
	cfg := s.cfgStore.Get()
	if cfg.EnableMentorMemory && strings.TrimSpace(req.MentorMemory) == "" {
		var memParts []string
		if s.profileStore != nil {
			if pm := s.profileStore.BuildCompactMemoryPrompt(req.TargetLang); pm != "" {
				memParts = append(memParts, pm)
			}
		}
		if len(memParts) == 0 && s.reflectionStore != nil {
			if rm := s.reflectionStore.BuildMemoryPrompt(1); rm != "" {
				memParts = append(memParts, rm)
			}
		}
		req.MentorMemory = strings.Join(memParts, "\n")
	}
	start := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), 90*time.Second)
	defer cancel()
	res, err := s.analyzer.AnalyzeTurn(ctx, req, cfg)
	if err != nil {
		log.Printf("[coach] turn error (%dms): %v", time.Since(start).Milliseconds(), err)
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	// If cloud mode ran with raw audio and local Praat acoustic engine is running, enrich with L3 F0 curve visualization ONLY
	// (NEVER pass NaturalRewrite as a fake reference sentence, and NEVER upgrade L2 multimodal phoneme perceptions to L3!)
	if res.AudioAnalyzed && res.Acoustic == nil && strings.TrimSpace(req.AudioBase64) != "" {
		aCtx, aCancel := context.WithTimeout(r.Context(), 8*time.Second)
		if rep, aErr := s.analyzer.AnalyzeAcoustic(aCtx, coach.AcousticAnalyzeRequest{
			UserAudioBase64: req.AudioBase64,
			RefText:         "",
			Lang:            res.DetectedTargetLang,
			Accent:          cfg.EnglishAccent,
		}, cfg); aErr == nil && rep.Available {
			res.Acoustic = &rep
		}
		aCancel()
	}

	// Update structured learner profile cleanly (strictly CLAIM-LEVEL evidence-gated!)
	if s.profileStore != nil {
		lang := res.DetectedTargetLang
		if lang == "" {
			lang = req.TargetLang
		}
		// 1. Detect autonomous recall of previously tracked DUE bridge expressions (whole-word + cross-session!)
		sessionID := time.Now().Format("2006-01-02")
		recalled := s.profileStore.DetectAutonomousRecall(lang, res.VerbatimTranscript, sessionID)
		if len(recalled) > 0 {
			res.RecalledTargets = recalled
		}
		// 2. Register any new Chinese code-switch bridge targets into Spaced Retrieval Queue
		for _, cs := range res.CodeSwitchFixes {
			s.profileStore.RecordCodeSwitch(lang, cs.Chinese, cs.Target, cs.Reading, cs.Explanation)
		}
		// 3. Record pronunciation observations ONLY when the specific issue itself has verified audio evidence (L2+ multimodal audio or verified L3)!
		// L0/L1 text-LLM hypotheses (including local free-conversation turns where Praat has insufficient_evidence) are STRICTLY rejected!
		for _, iss := range res.PronunciationIssues {
			evLvl := iss.EvidenceLevel
			if evLvl == "L2" || evLvl == "L3" || evLvl == "L4" {
				s.profileStore.RecordPronunciationObservation(lang, iss.IssueType, iss.Word, iss.Tip, evLvl, "", true)
			}
		}
	}

	log.Printf("[coach] turn ok engine=%s ev=%s audio=%v coachOnly=%v score=%d (%dms)", res.EngineUsed, res.EvidenceLevel, res.AudioAnalyzed, req.CoachOnly, res.PronunciationScore, time.Since(start).Milliseconds())
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "result": res})
}

func (s *Server) handleReflect(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req coach.ReflectionRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "对话记录格式错误")
		return
	}
	start := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
	defer cancel()
	rec, err := s.analyzer.GenerateReflection(ctx, req, s.cfgStore.Get())
	if err != nil {
		log.Printf("[coach] reflect error (%dms): %v", time.Since(start).Milliseconds(), err)
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	if s.reflectionStore != nil {
		if saved, sErr := s.reflectionStore.Save(rec); sErr == nil {
			rec = saved
		}
	}
	if s.profileStore != nil {
		lang := rec.TargetLang
		if lang == "mixed" || lang == "" {
			lang = "en"
		}
		for _, p := range rec.ThinkingPatterns {
			s.profileStore.RecordPhrasingHabit(lang, p, rec.NextPracticeGoal)
		}
		for _, cs := range rec.CodeSwitchTop {
			s.profileStore.RecordCodeSwitch(lang, cs.Chinese, cs.Target, cs.Reading, cs.Explanation)
		}
	}
	log.Printf("[coach] reflect ok engine=%s turns=%d avg=%d (%dms)", rec.EngineUsed, rec.TurnCount, rec.AvgScore, time.Since(start).Milliseconds())
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "reflection": rec})
}

func (s *Server) handleAnnotate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req coach.AnnotateRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 20*time.Second)
	defer cancel()
	res, err := s.analyzer.AnnotateMessage(ctx, req, s.cfgStore.Get())
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "result": res})
}

func (s *Server) handleLookup(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req coach.WordLookupRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 20*time.Second)
	defer cancel()
	res, err := s.analyzer.LookupWord(ctx, req, s.cfgStore.Get())
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "result": res})
}

func (s *Server) handleReflections(w http.ResponseWriter, r *http.Request) {
	if s.reflectionStore == nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "reflections": []any{}, "memorySummary": ""})
		return
	}
	switch r.Method {
	case http.MethodGet:
		cfg := s.cfgStore.Get()
		mem := ""
		if s.profileStore != nil {
			mem = s.profileStore.BuildCompactMemoryPrompt("")
		}
		if mem == "" {
			mem = s.reflectionStore.BuildMemoryPrompt(2)
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":            true,
			"reflections":   s.reflectionStore.List(),
			"memoryActive":  cfg.EnableMentorMemory,
			"memorySummary": mem,
		})
	case http.MethodDelete:
		id := r.URL.Query().Get("id")
		removed, err := s.reflectionStore.Delete(id)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "removed": removed})
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (s *Server) handleReflectionExport(w http.ResponseWriter, r *http.Request) {
	if s.reflectionStore == nil {
		http.Error(w, "not found", http.StatusNotFound)
		return
	}
	id := r.URL.Query().Get("id")
	rec, ok := s.reflectionStore.Get(id)
	if !ok {
		http.Error(w, "未找到该复盘记录", http.StatusNotFound)
		return
	}
	md := reflection.ExportMarkdown(rec)
	w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="echotalk-sage-%s.md"`, id))
	_, _ = w.Write([]byte(md))
}

func (s *Server) handleShadow(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req coach.ShadowRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 12<<20)).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "录音数据格式错误")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 50*time.Second)
	defer cancel()
	res, err := s.analyzer.EvaluateShadowing(ctx, req, s.cfgStore.Get())
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "result": res})
}

func (s *Server) handleTTS(w http.ResponseWriter, r *http.Request) {
	text := r.URL.Query().Get("text")
	lang := r.URL.Query().Get("lang")
	accent := r.URL.Query().Get("accent")
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
	defer cancel()
	data, ct, source, err := s.tts.Synthesize(ctx, text, lang, accent, s.cfgStore.Get())
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	w.Header().Set("Content-Type", ct)
	w.Header().Set("X-EchoTalk-TTS-Source", source)
	w.Header().Set("Cache-Control", "public, max-age=3600")
	_, _ = w.Write(data)
}

func (s *Server) handleTestEngine(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	var req struct {
		Settings config.Settings `json:"settings"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "参数错误")
		return
	}
	// Unified OfflineStrict policy: NEVER let /api/test-engine bypass saved OfflineStrict!
	savedCfg := s.cfgStore.Get()
	testCfg := req.Settings
	if savedCfg.OfflineStrict {
		testCfg.OfflineStrict = true
		testCfg.Engine = "local"
	}
	if testCfg.OfflineStrict || testCfg.Engine == "local" {
		if _, err := coach.ValidateLoopbackBaseURL(testCfg.Local.BaseURL); err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
	}
	start := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
	defer cancel()
	res, err := s.analyzer.AnalyzeTurn(ctx, coach.TurnRequest{
		Transcript: "Today I want to 练习一下 ordering ramen in Japanese.",
		TargetLang: "en",
		Level:      "intermediate",
		ScenarioID: "daily_chat",
	}, testCfg)
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":         true,
		"engineUsed": res.EngineUsed,
		"rewrite":    res.NaturalRewrite,
		"latencyMs":  time.Since(start).Milliseconds(),
	})
}

func (s *Server) handleVocab(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "words": s.vocabStore.List()})
	case http.MethodPost:
		var in vocab.Entry
		if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
			writeErr(w, http.StatusBadRequest, "词条格式错误")
			return
		}
		entry, existed, err := s.vocabStore.Save(in)
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "entry": entry, "existed": existed})
	case http.MethodPatch:
		var req struct {
			ID       string `json:"id"`
			Mastered bool   `json:"mastered"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeErr(w, http.StatusBadRequest, "更新格式错误")
			return
		}
		entry, err := s.vocabStore.ToggleMastered(req.ID, req.Mastered)
		if err != nil {
			writeErr(w, http.StatusNotFound, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "entry": entry})
	case http.MethodDelete:
		id := r.URL.Query().Get("id")
		removed, err := s.vocabStore.Delete(id)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "removed": removed})
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (s *Server) handleVocabExport(w http.ResponseWriter, r *http.Request) {
	format := strings.ToLower(r.URL.Query().Get("format"))
	words := s.vocabStore.List()
	dateStr := time.Now().Format("2006-01-02")
	switch format {
	case "csv":
		data, err := vocab.ExportCSV(words)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		w.Header().Set("Content-Type", "text/csv; charset=utf-8")
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="echotalk-vocab-%s.csv"`, dateStr))
		_, _ = w.Write(data)
	case "md":
		w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="echotalk-vocab-%s.md"`, dateStr))
		_, _ = w.Write([]byte(vocab.ExportMarkdown(words)))
	default:
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="echotalk-vocab-%s.json"`, dateStr))
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		_ = enc.Encode(words)
	}
}
