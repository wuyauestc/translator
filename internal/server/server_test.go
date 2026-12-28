package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"echotalk/internal/coach"
	"echotalk/internal/config"
	"echotalk/internal/live"
	"echotalk/internal/profile"
	"echotalk/internal/reflection"
	"echotalk/internal/vocab"
)

func TestEchoTalkServerRoutes(t *testing.T) {
	dir := t.TempDir()
	cfgStore, _ := config.NewStore(dir)
	vocabStore, _ := vocab.NewStore(dir)
	refStore, _ := reflection.NewStore(dir)
	profStore, _ := profile.NewStore(dir)
	srv := New(cfgStore, vocabStore, refStore, profStore, coach.NewAnalyzer(nil), coach.NewTTSService(nil), live.NewRelay(cfgStore, func() string { return profStore.BuildCompactMemoryPrompt("") }))
	h := srv.Handler()

	// Embedded UI serves cleanly
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "EchoTalk") {
		t.Fatalf("expected index.html, got %d", rec.Code)
	}

	// Scenarios endpoint
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/scenarios", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "japan_travel") {
		t.Fatalf("expected scenarios, got %d", rec.Code)
	}

	// Vocab save + list + CSV export
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/vocab", bytes.NewBufferString(`{"word":"切手","lang":"ja","reading":"きって","phonetic":"kitte","translation":"邮票","pronunciationTip":"注意促音 っ 停顿一拍"}`)))
	if rec.Code != 200 {
		t.Fatalf("vocab save failed: %d %s", rec.Code, rec.Body.String())
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/vocab", nil))
	var listResp struct {
		OK    bool          `json:"ok"`
		Words []vocab.Entry `json:"words"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &listResp); err != nil || len(listResp.Words) != 1 {
		t.Fatalf("vocab list mismatch: %v %s", err, rec.Body.String())
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/vocab/export?format=csv", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "切手") {
		t.Fatalf("csv export failed: %d", rec.Code)
	}

	// Sage Reflection generate + archive list + mentor memory check (free demo mode)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/coach/reflect", bytes.NewBufferString(`{"targetLang":"en","level":"intermediate","scenarioId":"sage_salon","turns":[{"role":"user","text":"Yesterday I went to 那个图书馆 and read a book.","score":86}]}`)))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "sageLetter") {
		t.Fatalf("reflect failed: %d %s", rec.Code, rec.Body.String())
	}

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/reflections", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "memorySummary") || !strings.Contains(rec.Body.String(), "下次对话时") {
		t.Fatalf("reflections list/memory failed: %d %s", rec.Code, rec.Body.String())
	}

	// Drills & Structured Profile endpoints
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/drills", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), "ja_pitch_hashi") {
		t.Fatalf("drills failed: %d", rec.Code)
	}

	// OfflineStrict blocks external cloud model listing AND /api/test-engine cloud bypass!
	cfg := cfgStore.Get()
	cfg.OfflineStrict = true
	_, _ = cfgStore.Save(cfg)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/models/gemini", bytes.NewBufferString(`{}`)))
	if rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 under OfflineStrict, got %d %s", rec.Code, rec.Body.String())
	}

	// Non-loopback local.baseUrl MUST be rejected (HTTP 400)!
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/settings", bytes.NewBufferString(`{"offlineStrict":true,"engine":"local","local":{"baseUrl":"https://evil.example.com:3891"}}`)))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for non-loopback local.baseUrl, got %d %s", rec.Code, rec.Body.String())
	}

	// Unattempted drill save (NO recording / NO verified evalID) MUST NOT write ANY pronunciation weakness!
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/profile/drill", bytes.NewBufferString(`{"lang":"en","skill":"英语咬舌音 /θ/ vs /s/","example":"think","speakingStatus":"not_attempted"}`)))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"recordedSpeaking":false`) {
		t.Fatalf("unattempted drill must not record speaking: %d %s", rec.Code, rec.Body.String())
	}
	if len(profStore.Snapshot().PronunciationSkills) != 0 {
		t.Fatalf("unattempted drill polluted PronunciationSkills: %+v", profStore.Snapshot().PronunciationSkills)
	}
}

func TestPhase251MultiTabOfflineCrossDrillAndClaimEvidence(t *testing.T) {
	dir := t.TempDir()
	cfgStore, _ := config.NewStore(dir)
	vocabStore, _ := vocab.NewStore(dir)
	refStore, _ := reflection.NewStore(dir)
	profStore, _ := profile.NewStore(dir)
	srv := New(cfgStore, vocabStore, refStore, profStore, coach.NewAnalyzer(nil), coach.NewTTSService(nil), live.NewRelay(cfgStore, nil))
	h := srv.Handler()

	// --- P0-1: Tab A enables OfflineStrict; Tab B (stale config) changes level or posts old config -> MUST NOT disable offline! ---
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/settings/offline", bytes.NewBufferString(`{"offlineStrict":true}`)))
	if rec.Code != 200 || !cfgStore.Get().OfflineStrict || cfgStore.Get().Engine != "local" {
		t.Fatalf("failed to enable offlineStrict: %d %s", rec.Code, rec.Body.String())
	}

	// Tab B updates learning level via PATCH /api/settings/preferences
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPatch, "/api/settings/preferences", bytes.NewBufferString(`{"level":"advanced"}`)))
	if rec.Code != 200 || !cfgStore.Get().OfflineStrict || cfgStore.Get().Level != "advanced" {
		t.Fatalf("preferences patch clobbered offlineStrict: %+v", cfgStore.Get())
	}

	// Tab B posts stale full settings JSON with offlineStrict=false & revision=1 (no confirmExitOffline)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/settings", bytes.NewBufferString(`{"revision":1,"offlineStrict":false,"engine":"auto","level":"advanced"}`)))
	if rec.Code != http.StatusConflict || !cfgStore.Get().OfflineStrict {
		t.Fatalf("expected 409 Conflict blocking stale tab offline downgrade, got %d %+v", rec.Code, cfgStore.Get())
	}

	// --- P0-2: Cross-drill evaluationId mismatch (Japanese obasan eval submitted under English think/sink) MUST be rejected! ---
	jaRep := coach.AcousticReport{
		Available:     true,
		EvidenceLevel: "L3",
		Verdict:       "review_suggested",
		Quality:       coach.AcousticQuality{OK: true},
	}
	evalID := srv.registerVerifiedEval(coach.AcousticAnalyzeRequest{
		DrillID:       "ja_long_vowel",
		Skill:         "日语长短音拍长",
		Lang:          "ja",
		DrillCategory: "prosody",
		TargetText:    "おばさん",
		RecordingID:   "rec_ja_1",
	}, &jaRep)

	rec = httptest.NewRecorder()
	crossBody, _ := json.Marshal(map[string]any{
		"drillId":        "en_th_s",
		"recordingId":    "rec_ja_1",
		"lang":           "en",
		"skill":          "英语咬舌音 /θ/ vs /s/",
		"example":        "think",
		"evaluationId":   evalID,
		"speakingStatus": "review_suggested",
	})
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/profile/drill", bytes.NewReader(crossBody)))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"recordedSpeaking":false`) {
		t.Fatalf("cross-drill eval MUST be rejected: %d %s", rec.Code, rec.Body.String())
	}
	if len(profStore.Snapshot().PronunciationSkills) != 0 {
		t.Fatalf("cross-drill race polluted PronunciationSkills: %+v", profStore.Snapshot().PronunciationSkills)
	}

	// --- P0-3: Free-conversation local turn with Praat insufficient_evidence + mock LLM phoneme claim MUST NOT pollute profile! ---
	mockLocal := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/asr":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok":                 true,
				"verbatimTranscript": "I think this is great.",
				"detectedLang":       "en",
			})
		case "/acoustic/analyze":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok": true,
				"report": map[string]any{
					"available":     true,
					"evidenceLevel": "L3",
					"verdict":       "insufficient_evidence",
					"durationMs":    1800,
					"medianF0Hz":    185.0,
					"pitchRangeSt":  5.2,
					"quality":       map[string]any{"ok": true, "snrDb": 22.0, "durationMs": 1800, "voicedRatio": 0.72},
					"userCurve":     []any{},
					"observations":  []string{"无同句示范对照，仅作可视化"},
				},
			})
		case "/chat/json":
			llmJSON := `{"userHeard":"I think this is great.","verbatimTranscript":"I think this is great.","detectedTargetLang":"en","naturalRewrite":"I think this is great.","pronunciationIssues":[{"word":"think","heardAs":"sink","standard":"/θɪŋk/","issueType":"test phoneme","tip":"hallucinated by text LLM"}],"aiReply":"Glad to hear that!"}`
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "text": llmJSON, "model": "mock-qwen"})
		}
	}))
	defer mockLocal.Close()

	c := cfgStore.Get()
	c.Local.BaseURL = mockLocal.URL // 127.0.0.1:<port>
	_, _ = cfgStore.SaveGuarded(c, false)

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/coach/turn", bytes.NewBufferString(`{"audioBase64":"UklGRiQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQAAAAA=","targetLang":"en","level":"intermediate"}`)))
	if rec.Code != 200 {
		t.Fatalf("local coach turn failed: %d %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), `"evidenceLevel":"L3"`) && !strings.Contains(rec.Body.String(), `"evidenceLevel":"L1"`) {
		t.Fatalf("expected turn diagnosis evidenceLevel to be L1 (not L3) when Praat has insufficient_evidence: %s", rec.Body.String())
	}
	if len(profStore.Snapshot().PronunciationSkills) != 0 {
		t.Fatalf("P0-3 FAILED: text-LLM hallucinated phoneme issue polluted L3 profile: %+v", profStore.Snapshot().PronunciationSkills)
	}
	if profStore.BuildCompactMemoryPrompt("en") != "" {
		t.Fatalf("P0-3 FAILED: unverified phoneme issue leaked into mentor memory: %s", profStore.BuildCompactMemoryPrompt("en"))
	}

	// --- Phase 2.5.2: GET /api/settings?redact=1 MUST strip API keys while preserving liveReady ---
	cKey := cfgStore.Get()
	cKey.Gemini.APIKey = "SUPER_SECRET_TEST_KEY_123"
	_, _ = cfgStore.SaveGuarded(cKey, false)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/settings?redact=1", nil))
	if rec.Code != 200 || strings.Contains(rec.Body.String(), "SUPER_SECRET_TEST_KEY_123") {
		t.Fatalf("redact=1 leaked API key: %s", rec.Body.String())
	}

	// --- Phase 2.5.2: VerifyShadowContentMatch strict check ('think' vs 'sink' & '') ---
	if st, _ := coach.VerifyShadowContentMatch("en", "think", "sink"); st != "mismatch" {
		t.Fatalf("expected 'think' vs 'sink' to be mismatch, got %s", st)
	}
	if st, _ := coach.VerifyShadowContentMatch("en", "think", ""); st != "insufficient_evidence" {
		t.Fatalf("expected empty heard to be insufficient_evidence, got %s", st)
	}
	if st, _ := coach.VerifyShadowContentMatch("en", "think", "Think!"); st != "matched" {
		t.Fatalf("expected 'think' vs 'Think!' to match, got %s", st)
	}
}

