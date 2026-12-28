package coach

import (
	"context"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"

	"echotalk/internal/config"
)

type rtFunc func(*http.Request) (*http.Response, error)

func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func okJSON(body string) *http.Response {
	return &http.Response{
		StatusCode: 200,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestGeminiMultimodalAudioPronunciationAndCodeSwitch(t *testing.T) {
	mockClient := &http.Client{
		Transport: rtFunc(func(r *http.Request) (*http.Response, error) {
			if !strings.Contains(r.URL.String(), "generativelanguage.googleapis.com") {
				t.Fatalf("unexpected URL: %s", r.URL.String())
			}
			bodyBytes, _ := io.ReadAll(r.Body)
			if !strings.Contains(string(bodyBytes), "inlineData") {
				t.Fatalf("expected raw audio inlineData in Gemini request")
			}
			return okJSON(`{
				"candidates": [{
					"content": {
						"parts": [{
							"text": "{\"userHeard\":\"Yesterday I went to 那个 图书馆.\",\"detectedTargetLang\":\"en\",\"naturalRewrite\":\"Yesterday I went to that library.\",\"naturalRewriteZh\":\"昨天我去了那个图书馆。\",\"codeSwitchFixes\":[{\"chinese\":\"那个图书馆\",\"target\":\"that library\",\"reading\":\"/ðæt ˈlaɪ.brer.i/\",\"explanation\":\"图书馆用 library\"}],\"pronunciationScore\":86,\"accuracyScore\":85,\"fluencyScore\":88,\"intonationScore\":84,\"pronunciationSummary\":\"语流自然，注意 library 中间 r 的卷舌音。\",\"pronunciationIssues\":[{\"word\":\"library\",\"heardAs\":\"laiberi\",\"standard\":\"/ˈlaɪ.brer.i/\",\"issueType\":\"辅音\",\"tip\":\"发 br 时舌尖轻轻卷起\"}],\"aiReply\":\"Nice! What kind of books do you enjoy reading at the library?\",\"aiReplyZh\":\"真棒！你在图书馆喜欢看哪类书？\",\"vocabSuggestions\":[{\"word\":\"library\",\"lang\":\"en\",\"phonetic\":\"/ˈlaɪ.brer.i/\",\"translation\":\"图书馆\",\"tip\":\"注意 br 连续发音\"}]}"
						}]
					}
				}]
			}`), nil
		}),
	}

	an := NewAnalyzer(mockClient)
	cfg := config.DefaultSettings()
	cfg.Gemini.APIKey = "AIza-test"

	res, err := an.AnalyzeTurn(context.Background(), TurnRequest{
		AudioBase64: "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=",
		AudioMime:   "audio/wav",
		TargetLang:  "en",
		Level:       "intermediate",
		ScenarioID:  "daily_chat",
	}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !res.AudioAnalyzed || res.PronunciationScore != 86 {
		t.Fatalf("expected audioAnalyzed=true score=86, got %+v", res)
	}
	if len(res.CodeSwitchFixes) != 1 || res.CodeSwitchFixes[0].Target != "that library" {
		t.Fatalf("unexpected code-switch fixes: %+v", res.CodeSwitchFixes)
	}
	if len(res.PronunciationIssues) != 1 || res.PronunciationIssues[0].Word != "library" {
		t.Fatalf("unexpected pronunciation issues: %+v", res.PronunciationIssues)
	}
}

func TestFreeDemoCodeSwitchCoach(t *testing.T) {
	mockClient := &http.Client{
		Transport: rtFunc(func(r *http.Request) (*http.Response, error) {
			tl := r.URL.Query().Get("tl")
			if tl == "ja" {
				return okJSON(`[[["昨日、ラーメン屋に行って美味しかったです！","input",null,"Kinou, raamen-ya ni itte oishikatta desu!"]],null,"ja"]`), nil
			}
			return okJSON(`[[["昨天去了拉面店，很好吃！","input"]],null,"zh-CN"]`), nil
		}),
	}
	an := NewAnalyzer(mockClient)
	cfg := config.DefaultSettings()
	res, err := an.AnalyzeTurn(context.Background(), TurnRequest{
		Transcript: "昨日、拉面店 に行って、とても 好吃 だった！",
		TargetLang: "ja",
		ScenarioID: "japan_travel",
	}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.EngineUsed != "free-demo" || !strings.Contains(res.NaturalRewrite, "ラーメン屋") {
		t.Fatalf("unexpected free demo result: %+v", res)
	}
}

func TestPhase261_LiveTurnIDReusesServerASRAndRejectsSpoofedClientTranscript(t *testing.T) {
	asrPostCalls := 0
	liveCacheGetCalls := 0
	acousticCalls := 0

	srv := http.NewServeMux()
	srv.HandleFunc("/asr", func(w http.ResponseWriter, r *http.Request) {
		asrPostCalls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true,"verbatimTranscript":"SHOULD_NOT_BE_CALLED","detectedLang":"ja"}`))
	})
	srv.HandleFunc("/asr/live-turn/lt_test_42", func(w http.ResponseWriter, r *http.Request) {
		liveCacheGetCalls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"ok": true,
			"verbatimTranscript": "最近仕事が忙しくて、ずっと早起しています。",
			"detectedLang": "ja",
			"asrBackend": "hybrid-phase26:ja_dual_ctc_qwen_consensus",
			"hasChineseBridge": true,
			"segments": [
				{"start":0.0,"end":1.2,"charStart":0,"charEnd":13,"text":"最近仕事が忙しくて、ずっと","lang":"ja","source":"sensevoice_ja_ctc","boundaryKind":"ctc_approx_window","uncertain":false,"scorable":true},
				{"start":1.2,"end":1.8,"charStart":13,"charEnd":15,"text":"早起","lang":"zh","source":"strict_consensus_zh","boundaryKind":"ctc_approx_window","jaCandidate":"雑チ","zhCandidate":"早起","uncertain":false,"scorable":false},
				{"start":1.8,"end":2.5,"charStart":15,"charEnd":21,"text":"しています。","lang":"ja","source":"sensevoice_ja_ctc","boundaryKind":"ctc_approx_window","uncertain":false,"scorable":true}
			]
		}`))
	})
	srv.HandleFunc("/acoustic/analyze", func(w http.ResponseWriter, r *http.Request) {
		acousticCalls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true,"report":{"available":true,"verdict":"insufficient_evidence","evidenceLevel":"L3","quality":{"ok":true,"voicedRatio":0.72}}}`))
	})
	srv.HandleFunc("/chat/json", func(w http.ResponseWriter, r *http.Request) {
		bodyBytes, _ := io.ReadAll(r.Body)
		bodyStr := string(bodyBytes)
		if strings.Contains(bodyStr, "SPOOFED_BROWSER_TEXT") {
			t.Fatalf("security violation: spoofed client transcript leaked into LLM prompt: %s", bodyStr)
		}
		if !strings.Contains(bodyStr, "最近仕事が忙しくて、ずっと早起しています。") {
			t.Fatalf("expected server-cached ASR transcript in LLM prompt, got: %s", bodyStr)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true,"model":"Qwen3-4B","text":"{\"intendedMeaning\":\"最近工作很忙，一直在早起。\",\"naturalRewrite\":\"最近仕事が忙しくて、ずっと早起きしています。\",\"naturalRewriteZh\":\"最近工作很忙，一直早起。\",\"codeSwitchFixes\":[{\"chinese\":\"早起\",\"target\":\"早起き (はやおき)\",\"reading\":\"hayao-ki\",\"explanation\":\"日语名词/动词用早起き\"}],\"pronunciationSummary\":\"语调平稳。\",\"pronunciationIssues\":[{\"word\":\"早起\",\"heardAs\":\"zaoqi\",\"standard\":\"はやおき\",\"issueType\":\"混说\",\"tip\":\"中文片段不应计入发音诊断\"}],\"aiReply\":\"大変ですね。朝は何時に起きていますか？\",\"aiReplyZh\":\"真辛苦，早上几点起？\"}"}`))
	})

	ts := httpServerForTest(t, srv)
	an := NewAnalyzer(nil)
	cfg := config.DefaultSettings()
	cfg.Engine = "local"
	cfg.OfflineStrict = true
	cfg.Local.BaseURL = ts

	res, err := an.AnalyzeTurn(context.Background(), TurnRequest{
		AudioBase64: "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=",
		AudioMime:   "audio/wav",
		CoachOnly:   true,
		LiveTurnID:  "lt_test_42",
		Transcript:  "SPOOFED_BROWSER_TEXT",
		TargetLang:  "ja",
	}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if asrPostCalls != 0 {
		t.Fatalf("expected 0 duplicate /asr POST calls when liveTurnId cache hits, got %d", asrPostCalls)
	}
	if liveCacheGetCalls != 1 {
		t.Fatalf("expected 1 /asr/live-turn GET call, got %d", liveCacheGetCalls)
	}
	if acousticCalls != 1 {
		t.Fatalf("expected Praat /acoustic/analyze to still run once on raw audio, got %d", acousticCalls)
	}
	if res.VerbatimTranscript != "最近仕事が忙しくて、ずっと早起しています。" {
		t.Fatalf("unexpected verbatim transcript: %q", res.VerbatimTranscript)
	}
	if len(res.LanguageSegments) != 3 {
		t.Fatalf("expected 3 preserved language segments, got %+v", res.LanguageSegments)
	}
	for _, seg := range res.LanguageSegments {
		if seg.Text == "早起" && seg.Scorable {
			t.Fatalf("Chinese replaced segment MUST have Scorable=false, got %+v", seg)
		}
	}
	if len(res.PronunciationIssues) != 0 {
		t.Fatalf("expected pronunciation critique on non-scorable Chinese segment '早起' to be stripped, got %+v", res.PronunciationIssues)
	}
}

func httpServerForTest(t *testing.T, h http.Handler) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	s := &http.Server{Handler: h}
	go func() { _ = s.Serve(ln) }()
	t.Cleanup(func() { _ = s.Close() })
	return "http://" + ln.Addr().String()
}
