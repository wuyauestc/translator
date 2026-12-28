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
