package coach

import (
	"context"
	"io"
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
