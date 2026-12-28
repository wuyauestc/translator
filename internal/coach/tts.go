package coach

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"time"

	"echotalk/internal/config"
)

type TTSService struct {
	client *http.Client
	mu     sync.Mutex
	cache  map[string]cachedAudio
}

type cachedAudio struct {
	data []byte
	ct   string
}

func NewTTSService(client *http.Client) *TTSService {
	if client == nil {
		client = &http.Client{Timeout: 15 * time.Second}
	}
	return &TTSService{
		client: client,
		cache:  make(map[string]cachedAudio),
	}
}

// CloudTTSMaxBudget bounds all online TTS attempts combined so local TTS fallback always retains >=10s of request budget.
const CloudTTSMaxBudget = 3200 * time.Millisecond

func (t *TTSService) Synthesize(ctx context.Context, text, lang, accent string, cfg config.Settings) ([]byte, string, string, error) {
	return t.SynthesizeWithCloudCtx(ctx, ctx, text, lang, accent, cfg)
}

func (t *TTSService) SynthesizeWithCloudCtx(ctx, cloudCtx context.Context, text, lang, accent string, cfg config.Settings) ([]byte, string, string, error) {
	if cloudCtx == nil {
		cloudCtx = ctx
	}
	clean := strings.TrimSpace(text)
	if clean == "" {
		return nil, "", "", errors.New("朗读内容为空")
	}
	if len([]rune(clean)) > 360 {
		clean = string([]rune(clean)[:360])
	}
	if accent == "" {
		accent = cfg.EnglishAccent
	}
	if accent == "" {
		accent = "us"
	}
	if lang == "" || lang == "mixed" {
		lang = inferSpeechLang(clean)
	}

	strictOffline := cfg.OfflineStrict || cfg.Engine == "local" || cloudCtx.Err() != nil
	cacheKey := fmt.Sprintf("%s|%s|%s|%v|%v", lang, accent, clean, strings.TrimSpace(cfg.OpenAI.APIKey) != "", strictOffline)
	t.mu.Lock()
	if hit, ok := t.cache[cacheKey]; ok {
		t.mu.Unlock()
		return hit.data, hit.ct, "cache", nil
	}
	t.mu.Unlock()

	tryLocalFallback := func() ([]byte, string, string, error) {
		if data, ct, backend, err := t.fetchLocalEngineTTS(ctx, clean, lang, accent, cfg.Local); err == nil && len(data) > 300 {
			return data, ct, backend, nil
		}
		if data, ct, err := t.synthesizeMacOffline(ctx, clean, lang, accent); err == nil && len(data) > 300 {
			return data, ct, "local-macos-say", nil
		}
		return nil, "", "", errors.New("本地离线 TTS 未就绪：请启动本地 MLX 引擎（scripts/start-local-engine.sh）")
	}

	// 0. Local Offline TTS Engine (Kokoro-82M via local-engine -> macOS offline `say` fallback)
	if strictOffline {
		data, ct, backend, err := tryLocalFallback()
		if err == nil {
			t.putCache(cacheKey, data, ct)
		}
		return data, ct, backend, err
	}

	// Bound ALL cloud TTS attempts combined under one shared sub-budget derived from cloudCtx:
	// - Cancels instantly if OfflineStrict turns ON mid-request (0 subsequent cloud providers attempted)
	// - Never starves local fallback when Wi-Fi hangs/times out
	cloudTryCtx, cancelCloudTry := context.WithTimeout(cloudCtx, CloudTTSMaxBudget)
	defer cancelCloudTry()

	// 1. If OpenAI API Key is configured, use OpenAI Neural TTS for studio-grade human voice
	if strings.TrimSpace(cfg.OpenAI.APIKey) != "" && cloudTryCtx.Err() == nil {
		oaiCtx, cancelOAI := context.WithTimeout(cloudTryCtx, 2000*time.Millisecond)
		data, ct, err := t.fetchOpenAITTS(oaiCtx, clean, cfg.OpenAI)
		cancelOAI()
		if err == nil && len(data) > 300 {
			t.putCache(cacheKey, data, ct)
			return data, ct, "openai-tts", nil
		}
	}

	// 2. Free Broadcast Cascade: Youdao Studio (short phrases/words) + Google Cloud TTS (words & full sentences)
	words := strings.Fields(clean)
	isShortEn := lang == "en" && len(words) <= 3 && len(clean) <= 42
	isShortJa := lang == "ja" && len([]rune(clean)) <= 16 && !strings.ContainsAny(clean, "。！？\n")

	type cand struct {
		url    string
		source string
	}
	var cands []cand

	switch lang {
	case "ja":
		if isShortJa {
			cands = append(cands, cand{
				url:    "https://dict.youdao.com/dictvoice?le=jap&audio=" + url.QueryEscape(clean),
				source: "youdao-jp",
			})
		}
		cands = append(cands, cand{
			url:    "https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=ja&q=" + url.QueryEscape(truncateRunes(clean, 180)),
			source: "google-ja",
		})
		if !isShortJa {
			stripped := strings.NewReplacer("。", " ", "！", " ", "？", " ", "、", " ").Replace(clean)
			cands = append(cands, cand{
				url:    "https://dict.youdao.com/dictvoice?le=jap&audio=" + url.QueryEscape(truncateRunes(stripped, 42)),
				source: "youdao-jp",
			})
		}
	case "zh", "zh-CN":
		cands = append(cands, cand{
			url:    "https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=zh-CN&q=" + url.QueryEscape(truncateRunes(clean, 180)),
			source: "google-zh",
		})
	default:
		yType := "2"
		gTl := "en-US"
		if accent == "uk" {
			yType = "1"
			gTl = "en-GB"
		}
		if isShortEn {
			cands = append(cands, cand{
				url:    fmt.Sprintf("https://dict.youdao.com/dictvoice?audio=%s&type=%s", url.QueryEscape(clean), yType),
				source: "youdao-" + accent,
			})
		}
		cands = append(cands, cand{
			url:    fmt.Sprintf("https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=%s&q=%s", gTl, url.QueryEscape(truncateRunes(clean, 180))),
			source: "google-" + accent,
		})
	}

	var lastErr error
	for _, c := range cands {
		if cloudTryCtx.Err() != nil {
			break
		}
		perCandCtx, cancelCand := context.WithTimeout(cloudTryCtx, 1800*time.Millisecond)
		data, ct, err := t.fetchAudioURL(perCandCtx, c.url)
		cancelCand()
		if err == nil && len(data) > 300 {
			t.putCache(cacheKey, data, ct)
			return data, ct, c.source, nil
		}
		lastErr = err
	}
	// 3. Automatic local fallback when Wi-Fi disconnects, times out, or OfflineStrict was switched ON mid-request!
	if data, ct, backend, err := tryLocalFallback(); err == nil {
		return data, ct, backend, nil
	}
	if lastErr == nil {
		lastErr = cloudTryCtx.Err()
	}
	if lastErr == nil {
		lastErr = errors.New("TTS 音频获取失败")
	}
	return nil, "", "", lastErr
}

func (t *TTSService) putCache(k string, data []byte, ct string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.cache) > 120 {
		t.cache = make(map[string]cachedAudio)
	}
	t.cache[k] = cachedAudio{data: data, ct: ct}
}

func (t *TTSService) fetchLocalEngineTTS(ctx context.Context, text, lang, accent string, lCfg config.LocalConfig) ([]byte, string, string, error) {
	base, err := ValidateLoopbackBaseURL(lCfg.BaseURL)
	if err != nil {
		return nil, "", "", err
	}
	voice := lCfg.TTSVoiceEn
	if lang == "ja" {
		voice = lCfg.TTSVoiceJa
	} else if accent == "uk" && (voice == "" || strings.HasPrefix(voice, "af_") || strings.HasPrefix(voice, "am_")) {
		voice = "bf_emma"
	}
	payload, _ := json.Marshal(map[string]any{
		"text":   text,
		"lang":   lang,
		"accent": accent,
		"voice":  voice,
	})
	cctx, cancel := context.WithTimeout(ctx, 12*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodPost, base+"/tts", bytes.NewReader(payload))
	if err != nil {
		return nil, "", "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := localHTTPClient(12 * time.Second).Do(req)
	if err != nil {
		return nil, "", "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, "", "", fmt.Errorf("local TTS HTTP %d", resp.StatusCode)
	}
	ct := resp.Header.Get("Content-Type")
	if ct == "" {
		ct = "audio/wav"
	}
	backend := strings.TrimSpace(resp.Header.Get("X-Local-TTS-Backend"))
	if backend == "" {
		backend = "local-unknown"
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	return data, strings.Split(ct, ";")[0], backend, err
}

func (t *TTSService) synthesizeMacOffline(ctx context.Context, text, lang, accent string) ([]byte, string, error) {
	if runtime.GOOS != "darwin" {
		return nil, "", errors.New("not macOS")
	}
	voice := "Samantha"
	switch lang {
	case "ja":
		voice = "Kyoko"
	case "zh", "zh-CN":
		voice = "Tingting"
	default:
		if accent == "uk" {
			voice = "Daniel"
		}
	}
	tmp, err := os.CreateTemp("", "echotalk-tts-*.wav")
	if err != nil {
		return nil, "", err
	}
	tmpPath := tmp.Name()
	_ = tmp.Close()
	defer os.Remove(tmpPath)

	cctx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()
	cmd := exec.CommandContext(cctx, "say", "-v", voice, text, "-o", tmpPath, "--data-format=LEI16@22050")
	if err := cmd.Run(); err != nil {
		// Retry default voice if named voice unavailable
		cmd2 := exec.CommandContext(cctx, "say", text, "-o", tmpPath, "--data-format=LEI16@22050")
		if err2 := cmd2.Run(); err2 != nil {
			return nil, "", err2
		}
	}
	data, err := os.ReadFile(tmpPath)
	return data, "audio/wav", err
}

func (t *TTSService) fetchOpenAITTS(ctx context.Context, text string, oai config.OpenAIConfig) ([]byte, string, error) {
	base := strings.TrimRight(oai.BaseURL, "/")
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	voice := oai.Voice
	if voice == "" {
		voice = "coral"
	}
	payload, _ := json.Marshal(map[string]any{
		"model":           "gpt-4o-mini-tts",
		"voice":           voice,
		"input":           text,
		"response_format": "mp3",
	})
	cctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodPost, base+"/audio/speech", bytes.NewReader(payload))
	if err != nil {
		return nil, "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(oai.APIKey))
	resp, err := t.client.Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, "", fmt.Errorf("OpenAI TTS HTTP %d", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	return data, "audio/mpeg", err
}

func (t *TTSService) fetchAudioURL(ctx context.Context, endpoint string) ([]byte, string, error) {
	cctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, "", err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36")
	resp, err := t.client.Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if resp.StatusCode != http.StatusOK || (!strings.Contains(ct, "audio") && !strings.Contains(ct, "octet-stream")) {
		return nil, "", fmt.Errorf("HTTP %d (%s)", resp.StatusCode, ct)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return nil, "", err
	}
	if !strings.Contains(ct, "audio") {
		ct = "audio/mpeg"
	}
	return data, strings.Split(ct, ";")[0], nil
}

func inferSpeechLang(s string) string {
	for _, r := range s {
		if r >= 0x3040 && r <= 0x30FF {
			return "ja"
		}
	}
	var han, latin int
	for _, r := range s {
		if r >= 0x4E00 && r <= 0x9FFF {
			han++
		} else if (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') {
			latin++
		}
	}
	if han > latin {
		return "zh-CN"
	}
	return "en"
}

func truncateRunes(s string, max int) string {
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	return string(r[:max])
}
