package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"echotalk/internal/coach"
	"echotalk/internal/config"
	"echotalk/internal/live"
	"echotalk/internal/profile"
	"echotalk/internal/reflection"
	"echotalk/internal/vocab"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func newTestServerWithClients(t *testing.T, cloudClient *http.Client) (*Server, *config.Store, *reflection.Store, *profile.Store, http.Handler) {
	t.Helper()
	dir := t.TempDir()
	cfgStore, err := config.NewStore(dir)
	if err != nil {
		t.Fatalf("config store: %v", err)
	}
	vocabStore, _ := vocab.NewStore(dir)
	refStore, _ := reflection.NewStore(dir)
	profStore, _ := profile.NewStore(dir)
	srv := New(
		cfgStore,
		vocabStore,
		refStore,
		profStore,
		coach.NewAnalyzer(cloudClient),
		coach.NewTTSService(cloudClient),
		live.NewRelay(cfgStore, func() string { return profStore.BuildCompactMemoryPrompt("") }),
	)
	return srv, cfgStore, refStore, profStore, srv.Handler()
}

// P0-1 (Go): Turning on OfflineStrict while an online TTS request is in-flight MUST cancel/prevent any subsequent cloud TTS attempts.
func TestPhase253_P01_OfflineSwitchCancelsInFlightCloudTTS(t *testing.T) {
	youdaoEntered := make(chan struct{})
	releaseYoudao := make(chan struct{})
	var googleAttempts atomic.Int32
	var localAttempts atomic.Int32

	mockLocal := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/tts" {
			localAttempts.Add(1)
			w.Header().Set("Content-Type", "audio/wav")
			w.Header().Set("X-Local-TTS-Backend", "local-kokoro")
			_, _ = w.Write(bytes.Repeat([]byte("W"), 512))
			return
		}
		http.NotFound(w, r)
	}))
	defer mockLocal.Close()

	var once sync.Once
	cloudHTTP := &http.Client{
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			host := req.URL.Host
			if strings.Contains(host, "youdao.com") {
				once.Do(func() { close(youdaoEntered) })
				select {
				case <-req.Context().Done():
					return nil, req.Context().Err()
				case <-releaseYoudao:
					return &http.Response{
						StatusCode: http.StatusBadGateway,
						Header:     make(http.Header),
						Body:       io.NopCloser(strings.NewReader("upstream fail")),
					}, nil
				}
			}
			if strings.Contains(host, "google.com") {
				googleAttempts.Add(1)
				return &http.Response{
					StatusCode: http.StatusBadGateway,
					Header:     make(http.Header),
					Body:       io.NopCloser(strings.NewReader("blocked mock")),
				}, nil
			}
			return nil, io.EOF
		}),
	}

	_, cfgStore, _, _, h := newTestServerWithClients(t, cloudHTTP)
	cfg := cfgStore.Get()
	cfg.OfflineStrict = false
	cfg.Engine = "auto"
	cfg.Local.BaseURL = mockLocal.URL
	_, _ = cfgStore.Save(cfg)

	type ttsRes struct {
		code   int
		source string
	}
	doneCh := make(chan ttsRes, 1)
	go func() {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/tts?lang=en&text=hello", nil))
		doneCh <- ttsRes{code: rec.Code, source: rec.Header().Get("X-EchoTalk-TTS-Source")}
	}()

	<-youdaoEntered

	// User enables OfflineStrict while Youdao TTS is still pending
	offRec := httptest.NewRecorder()
	h.ServeHTTP(offRec, httptest.NewRequest(http.MethodPost, "/api/settings/offline", bytes.NewBufferString(`{"offlineStrict":true}`)))
	if offRec.Code != http.StatusOK || !cfgStore.Get().OfflineStrict {
		t.Fatalf("failed to enable offlineStrict: %d %s", offRec.Code, offRec.Body.String())
	}

	// Release Youdao failure (in case context wasn't already canceled)
	close(releaseYoudao)

	res := <-doneCh
	if got := googleAttempts.Load(); got != 0 {
		t.Fatalf("P0-1 FAILED: expected 0 cloud Google TTS attempts after OfflineStrict turned ON, got %d", got)
	}
	if res.code != http.StatusOK || localAttempts.Load() == 0 {
		t.Fatalf("expected clean fallback to local TTS after offline switch, got HTTP %d source=%q localAttempts=%d", res.code, res.source, localAttempts.Load())
	}
}

// P1-1 (Go): GET /api/settings never leaks raw API keys, and stale tab saving non-credential fields never resurrects deleted/rotated keys.
func TestPhase253_P11_TriStateCredentialsNoResurrection(t *testing.T) {
	_, cfgStore, _, _, h := newTestServerWithClients(t, nil)

	// Initial setup: both Gemini and OpenAI keys configured
	initCfg := cfgStore.Get()
	initCfg.Gemini.APIKey = "GEMINI_INITIAL_KEY_111"
	initCfg.OpenAI.APIKey = "OPENAI_INITIAL_KEY_222"
	_, _ = cfgStore.Save(initCfg)

	// Tab B loads GET /api/settings (even WITHOUT ?redact=1!) -> MUST NOT expose raw key strings on wire
	getB := httptest.NewRecorder()
	h.ServeHTTP(getB, httptest.NewRequest(http.MethodGet, "/api/settings", nil))
	if strings.Contains(getB.Body.String(), "GEMINI_INITIAL_KEY_111") || strings.Contains(getB.Body.String(), "OPENAI_INITIAL_KEY_222") {
		t.Fatalf("P1-1 FAILED: GET /api/settings exposed raw API keys on wire: %s", getB.Body.String())
	}
	var tabBView struct {
		LiveReady bool            `json:"liveReady"`
		Settings  config.Settings `json:"settings"`
	}
	if err := json.Unmarshal(getB.Body.Bytes(), &tabBView); err != nil {
		t.Fatalf("unmarshal settings: %v", err)
	}
	if !tabBView.LiveReady {
		t.Fatalf("expected liveReady=true when server has stored keys")
	}

	// Tab A explicitly deletes Gemini key (clearKey=true) and rotates OpenAI key to V2
	tabAPayload := map[string]any{
		"engine":        "auto",
		"englishAccent": "us",
		"gemini": map[string]any{
			"apiKey":   "",
			"clearKey": true,
		},
		"openai": map[string]any{
			"apiKey": "OPENAI_ROTATED_KEY_V2",
		},
	}
	rawA, _ := json.Marshal(tabAPayload)
	recA := httptest.NewRecorder()
	h.ServeHTTP(recA, httptest.NewRequest(http.MethodPost, "/api/settings", bytes.NewReader(rawA)))
	if recA.Code != http.StatusOK {
		t.Fatalf("Tab A save failed: %d %s", recA.Code, recA.Body.String())
	}
	if cfgStore.Get().Gemini.APIKey != "" || cfgStore.Get().OpenAI.APIKey != "OPENAI_ROTATED_KEY_V2" {
		t.Fatalf("Tab A delete/rotate did not persist cleanly: gemini=%q openai=%q", cfgStore.Get().Gemini.APIKey, cfgStore.Get().OpenAI.APIKey)
	}

	// Tab B only changes englishAccent to "uk" and posts its settings form (blank apiKey fields, clearKey=false)
	tabBView.Settings.EnglishAccent = "uk"
	rawB, _ := json.Marshal(tabBView.Settings)
	recB := httptest.NewRecorder()
	h.ServeHTTP(recB, httptest.NewRequest(http.MethodPost, "/api/settings", bytes.NewReader(rawB)))
	if recB.Code != http.StatusOK {
		t.Fatalf("Tab B save failed: %d %s", recB.Code, recB.Body.String())
	}
	afterB := cfgStore.Get()
	if afterB.EnglishAccent != "uk" {
		t.Fatalf("expected englishAccent=uk, got %q", afterB.EnglishAccent)
	}
	if afterB.Gemini.APIKey != "" {
		t.Fatalf("P1-1 FAILED: deleted Gemini API key was resurrected: %q", afterB.Gemini.APIKey)
	}
	if afterB.OpenAI.APIKey != "OPENAI_ROTATED_KEY_V2" {
		t.Fatalf("P1-1 FAILED: rotated OpenAI API key was overwritten: %q", afterB.OpenAI.APIKey)
	}
}

// P1-2 (Go): Both immediate disconnect AND hanging/timing-out cloud TTS providers MUST fall back promptly to local TTS.
func TestPhase253_P12_CloudTTSTimeoutPreservesLocalFallbackBudget(t *testing.T) {
	var localCalls atomic.Int32
	mockLocal := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/tts" {
			localCalls.Add(1)
			w.Header().Set("Content-Type", "audio/wav")
			w.Header().Set("X-Local-TTS-Backend", "local-kokoro")
			_, _ = w.Write(bytes.Repeat([]byte("A"), 600))
			return
		}
		http.NotFound(w, r)
	}))
	defer mockLocal.Close()

	var hangMode atomic.Bool
	cloudHTTP := &http.Client{
		Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			if !hangMode.Load() {
				return nil, io.ErrUnexpectedEOF
			}
			<-req.Context().Done()
			return nil, req.Context().Err()
		}),
	}

	_, cfgStore, _, _, h := newTestServerWithClients(t, cloudHTTP)
	cfg := cfgStore.Get()
	cfg.OfflineStrict = false
	cfg.Engine = "auto"
	cfg.OpenAI.APIKey = "sk-test-timeout-key"
	cfg.Local.BaseURL = mockLocal.URL
	_, _ = cfgStore.Save(cfg)

	// Case 1: Immediate network failure
	hangMode.Store(false)
	tFast := time.Now()
	recFast := httptest.NewRecorder()
	h.ServeHTTP(recFast, httptest.NewRequest(http.MethodGet, "/api/tts?lang=en&text=Immediate+disconnect+test", nil))
	fastElapsed := time.Since(tFast)
	if recFast.Code != http.StatusOK || localCalls.Load() != 1 {
		t.Fatalf("P1-2 immediate disconnect fallback failed: HTTP %d localCalls=%d", recFast.Code, localCalls.Load())
	}

	// Case 2: Blackhole hanging timeout across OpenAI + Youdao + Google
	hangMode.Store(true)
	t0 := time.Now()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/tts?lang=en&text=Hello+world+offline+fallback", nil))
	elapsed := time.Since(t0)
	t.Logf("Local TTS fallback latency: immediate_disconnect=%v, blackhole_timeout=%v", fastElapsed, elapsed)

	if rec.Code != http.StatusOK || localCalls.Load() != 2 {
		t.Fatalf("P1-2 FAILED: cloud timeout starved local TTS fallback (HTTP %d, localCalls=%d, elapsed=%v, body=%s)", rec.Code, localCalls.Load(), elapsed, rec.Body.String())
	}
	if elapsed > 5*time.Second {
		t.Fatalf("P1-2 FAILED: cloud timeout took too long before local fallback (%v > 5s)", elapsed)
	}
}

// P1-3 (Go): Shadowing content normalization (extra Chinese rejected, curly apostrophes normalized, Japanese reading/Kanji honesty, untrusted client transcript ignored when ASR empty).
func TestPhase253_P13_ShadowingNormalizationAndUntrustedTranscript(t *testing.T) {
	if st, _ := coach.VerifyShadowContentMatch("en", "think", "我在说 think 这个单词"); st != "mismatch" {
		t.Fatalf("P1-3 FAILED: expected extra Chinese around English target to be mismatch, got %s", st)
	}
	if st, _ := coach.VerifyShadowContentMatch("en", "I’m fine", "I'm fine"); st != "matched" {
		t.Fatalf("P1-3 FAILED: expected curly vs straight apostrophe 'I’m fine' vs \"I'm fine\" to match, got %s", st)
	}
	if st, _ := coach.VerifyShadowContentMatch("ja", "私は学生です", "わたしはがくせいです"); st == "mismatch" {
		t.Fatalf("P1-3 FAILED: Kanji target vs matching-skeleton Kana without reading must NOT be falsely rejected as mismatch, got %s", st)
	}

	// Verify local shadowing ignores untrusted client req.Transcript when local Whisper returns empty ""
	mockLocal := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/acoustic/analyze":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"ok": true,
				"report": map[string]any{
					"available":     true,
					"evidenceLevel": "L3",
					"verdict":       "clear",
					"durationMs":    750,
					"refDurationMs": 750,
					"durationRatio": 1.0,
					"quality":       map[string]any{"ok": true, "snrDb": 24.0, "durationMs": 750, "voicedRatio": 0.8},
					"userCurve":     []any{},
					"refCurve":      []any{},
					"observations":  []string{"ok"},
				},
			})
		case "/asr":
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "verbatimTranscript": ""})
		}
	}))
	defer mockLocal.Close()

	_, cfgStore, _, _, h := newTestServerWithClients(t, nil)
	cfg := cfgStore.Get()
	cfg.OfflineStrict = true
	cfg.Engine = "local"
	cfg.Local.BaseURL = mockLocal.URL
	_, _ = cfgStore.Save(cfg)

	body := `{"targetSentence":"think","targetLang":"en","audioBase64":"UklGRiQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQAAAAA=","transcript":"think"}`
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/coach/shadow", bytes.NewBufferString(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("shadow request failed: %d %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), `"passed":true`) {
		t.Fatalf("P1-3 FAILED: untrusted client transcript 'think' bypassed empty local ASR: %s", rec.Body.String())
	}
}

// P1-4 (Go): Mixed-evidence reflection (1 clean L2 turn + 1 L1 text turn with missing issue evidenceLevel) MUST NOT pollute pronunciationRoots or mentor memory.
func TestPhase253_P14_MixedEvidenceReflectionNoPronunciationPollution(t *testing.T) {
	var seenPrompt string
	mockLocal := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/chat/json" {
			var body struct {
				Prompt string `json:"prompt"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			seenPrompt = body.Prompt
			// Mock LLM tries to echo the unverified L1 phoneme guess into pronunciationRoots
			respJSON := `{"title":"Mixed Session","sageLetter":"Good effort.","strengths":["Clear flow"],"thinkingPatterns":["Direct word-for-word translation"],"pronunciationRoots":["/θ/ pronounced as /s/ in think"],"nextPracticeGoal":"Practice library in context"}`
			_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "text": respJSON, "model": "mock-qwen"})
			return
		}
		http.NotFound(w, r)
	}))
	defer mockLocal.Close()

	_, cfgStore, refStore, _, h := newTestServerWithClients(t, nil)
	cfg := cfgStore.Get()
	cfg.OfflineStrict = true
	cfg.Engine = "local"
	cfg.Local.BaseURL = mockLocal.URL
	_, _ = cfgStore.Save(cfg)

	reqPayload := map[string]any{
		"targetLang": "en",
		"level":      "intermediate",
		"scenarioId": "daily_chat",
		"turns": []map[string]any{
			{
				"role":          "user",
				"text":          "Good morning, how are you doing?",
				"score":         90,
				"evidenceLevel": "L2",
				"issues":        []any{},
			},
			{
				"role":          "user",
				"text":          "I think this book is great.",
				"score":         0,
				"evidenceLevel": "L1",
				"issues": []map[string]any{
					{
						"word":      "think",
						"heardAs":   "sink",
						"issueType": "dental fricative /θ/",
						"tip":       "unverified text guess without own evidenceLevel",
					},
				},
			},
		},
	}
	raw, _ := json.Marshal(reqPayload)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/coach/reflect", bytes.NewReader(raw)))
	if rec.Code != http.StatusOK {
		t.Fatalf("reflect failed: %d %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(seenPrompt, "verifiedAudioIssue: think") {
		t.Fatalf("P1-4 FAILED: L1 issue with empty evidenceLevel was injected into prompt as verifiedAudioIssue:\n%s", seenPrompt)
	}
	var out struct {
		Reflection reflection.Record `json:"reflection"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &out)
	if len(out.Reflection.PronunciationRoots) != 0 {
		t.Fatalf("P1-4 FAILED: ungrounded L1 pronunciationRoot polluted reflection record: %+v", out.Reflection.PronunciationRoots)
	}
	if mem := refStore.BuildMemoryPrompt(2); strings.Contains(mem, "Pronunciation roots") || strings.Contains(mem, "/θ/") || strings.Contains(mem, " in think") {
		t.Fatalf("P1-4 FAILED: ungrounded L1 pronunciationRoot leaked into mentor memory prompt: %s", mem)
	}
}
