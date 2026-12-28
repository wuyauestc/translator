package config

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

type GeminiConfig struct {
	APIKey     string `json:"apiKey"`
	HasKey     bool   `json:"hasKey,omitempty"`
	ClearKey   bool   `json:"clearKey,omitempty"`
	LiveModel  string `json:"liveModel"`
	CoachModel string `json:"coachModel"`
	Voice      string `json:"voice"`
}

type OpenAIConfig struct {
	APIKey        string `json:"apiKey"`
	HasKey        bool   `json:"hasKey,omitempty"`
	ClearKey      bool   `json:"clearKey,omitempty"`
	BaseURL       string `json:"baseUrl"`
	RealtimeModel string `json:"realtimeModel"`
	CoachModel    string `json:"coachModel"`
	Voice         string `json:"voice"`
}

type DeepSeekConfig struct {
	APIKey   string `json:"apiKey"`
	HasKey   bool   `json:"hasKey,omitempty"`
	ClearKey bool   `json:"clearKey,omitempty"`
	BaseURL  string `json:"baseUrl"`
	Model    string `json:"model"`
}

type LocalConfig struct {
	BaseURL      string `json:"baseUrl"`
	LLMModel     string `json:"llmModel"`     // e.g. mlx-community/Qwen3-4B-4bit or mlx-community/Qwen3-8B-4bit
	WhisperModel string `json:"whisperModel"` // e.g. mlx-community/whisper-large-v3-turbo
	TTSVoiceEn   string `json:"ttsVoiceEn"`   // e.g. af_heart / bm_george
	TTSVoiceJa   string `json:"ttsVoiceJa"`   // e.g. jf_alpha / macos:Kyoko
	AutoStart    bool   `json:"autoStart"`
}

type Settings struct {
	Revision           int64          `json:"revision"`           // monotonic version preventing stale tabs from clobbering privacy policy
	Engine             string         `json:"engine"`             // auto | gemini | openai | deepseek | local | free
	OfflineStrict      bool           `json:"offlineStrict"`      // hard-blocks ALL external network requests & cloud fallbacks!
	Mode               string         `json:"mode"`               // live | turn
	TargetLang         string         `json:"targetLang"`         // en | ja | mixed
	Level              string         `json:"level"`              // beginner | intermediate | advanced
	FeedbackStyle      string         `json:"feedbackStyle"`      // sage | sidecar | strict
	EnableMentorMemory bool           `json:"enableMentorMemory"` // inject recent structured profile + reflection insights into next session
	ScenarioID         string         `json:"scenarioId"`
	AutoPlayReply      bool           `json:"autoPlayReply"`
	ShowTranslation    bool           `json:"showTranslation"`
	ShowReading        bool           `json:"showReading"`
	EnglishAccent      string         `json:"englishAccent"` // us | uk
	SpeechRate         float64        `json:"speechRate"`
	ProxyURL           string         `json:"proxyUrl"`
	Gemini             GeminiConfig   `json:"gemini"`
	OpenAI             OpenAIConfig   `json:"openai"`
	DeepSeek           DeepSeekConfig `json:"deepseek"`
	Local              LocalConfig    `json:"local"`
}

func DefaultSettings() Settings {
	return Settings{
		Revision:        1,
		Engine:          "auto",
		Mode:            "turn",
		TargetLang:         "en",
		Level:              "intermediate",
		FeedbackStyle:      "sage",
		EnableMentorMemory: true,
		ScenarioID:         "sage_salon",
		AutoPlayReply:   true,
		ShowTranslation: true,
		ShowReading:     true,
		EnglishAccent:   "us",
		SpeechRate:      1.0,
		ProxyURL:        "",
		Gemini: GeminiConfig{
			LiveModel:  "gemini-4-live",
			CoachModel: "gemini-3.8-flash",
			Voice:      "Aoede",
		},
		OpenAI: OpenAIConfig{
			BaseURL:       "https://api.openai.com/v1",
			RealtimeModel: "gpt-4o-realtime-preview",
			CoachModel:    "gpt-4o-mini",
			Voice:         "coral",
		},
		DeepSeek: DeepSeekConfig{
			BaseURL: "https://api.deepseek.com/v1",
			Model:   "deepseek-chat",
		},
		Local: LocalConfig{
			BaseURL:      "http://127.0.0.1:3891",
			LLMModel:     "mlx-community/Qwen3-4B-4bit",
			WhisperModel: "mlx-community/whisper-large-v3-turbo",
			TTSVoiceEn:   "af_heart",
			TTSVoiceJa:   "jf_alpha",
			AutoStart:    true,
		},
	}
}

func ResolveDataDir() (string, error) {
	base, err := os.UserConfigDir()
	if err != nil {
		base = "."
	}
	dir := filepath.Join(base, "EchoTalk")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	return dir, nil
}

type Store struct {
	mu       sync.RWMutex
	path     string
	settings Settings
	onlineCh chan struct{} // open while online; closed immediately when OfflineStrict turns ON
}

func NewStore(dataDir string) (*Store, error) {
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, err
	}
	s := &Store{
		path:     filepath.Join(dataDir, "config.json"),
		settings: DefaultSettings(),
		onlineCh: make(chan struct{}),
	}
	_ = s.load()
	if s.settings.OfflineStrict {
		close(s.onlineCh)
		s.onlineCh = nil
	}
	return s, nil
}

// PublicSettings strips raw API keys from every HTTP response while exposing boolean HasKey status.
func PublicSettings(cfg Settings) Settings {
	cfg.Gemini.HasKey = strings.TrimSpace(cfg.Gemini.APIKey) != ""
	cfg.Gemini.APIKey = ""
	cfg.Gemini.ClearKey = false

	cfg.OpenAI.HasKey = strings.TrimSpace(cfg.OpenAI.APIKey) != ""
	cfg.OpenAI.APIKey = ""
	cfg.OpenAI.ClearKey = false

	cfg.DeepSeek.HasKey = strings.TrimSpace(cfg.DeepSeek.APIKey) != ""
	cfg.DeepSeek.APIKey = ""
	cfg.DeepSeek.ClearKey = false
	return cfg
}

// HasLiveCredentials reports whether real-time voice mode is ready (either local engine or stored cloud keys).
func HasLiveCredentials(cfg Settings) bool {
	return cfg.OfflineStrict || cfg.Engine == "local" ||
		strings.TrimSpace(cfg.Gemini.APIKey) != "" ||
		strings.TrimSpace(cfg.OpenAI.APIKey) != ""
}

// ResolveCredentials applies tri-state credential intent against existing stored settings:
//   - ClearKey == true      -> delete stored key ("")
//   - non-empty APIKey      -> replace with new key
//   - empty APIKey & !Clear -> keep existing stored key untouched
func ResolveCredentials(next *Settings, cur Settings) {
	resolve := func(in string, clear bool, existing string) string {
		if clear {
			return ""
		}
		if v := strings.TrimSpace(in); v != "" {
			return v
		}
		return existing
	}
	next.Gemini.APIKey = resolve(next.Gemini.APIKey, next.Gemini.ClearKey, cur.Gemini.APIKey)
	next.Gemini.ClearKey = false
	next.Gemini.HasKey = false

	next.OpenAI.APIKey = resolve(next.OpenAI.APIKey, next.OpenAI.ClearKey, cur.OpenAI.APIKey)
	next.OpenAI.ClearKey = false
	next.OpenAI.HasKey = false

	next.DeepSeek.APIKey = resolve(next.DeepSeek.APIKey, next.DeepSeek.ClearKey, cur.DeepSeek.APIKey)
	next.DeepSeek.ClearKey = false
	next.DeepSeek.HasKey = false
}

// CloudContext returns a context that is canceled immediately if OfflineStrict is already active
// OR the instant OfflineStrict is enabled while an outbound cloud request is in flight.
func (s *Store) CloudContext(parent context.Context) (context.Context, context.CancelFunc) {
	s.mu.RLock()
	offline := s.settings.OfflineStrict || s.settings.Engine == "local"
	ch := s.onlineCh
	s.mu.RUnlock()

	ctx, cancel := context.WithCancel(parent)
	if offline || ch == nil {
		cancel()
		return ctx, cancel
	}
	go func() {
		select {
		case <-ch:
			cancel()
		case <-ctx.Done():
		}
	}()
	return ctx, cancel
}

func fillDefaults(cfg *Settings) {
	d := DefaultSettings()
	if cfg.Revision <= 0 {
		cfg.Revision = 1
	}
	if cfg.OfflineStrict {
		cfg.Engine = "local"
	}
	if cfg.Engine == "" {
		cfg.Engine = d.Engine
	}
	if cfg.Mode == "" {
		cfg.Mode = d.Mode
	}
	if cfg.TargetLang == "" {
		cfg.TargetLang = d.TargetLang
	}
	if cfg.Level == "" {
		cfg.Level = d.Level
	}
	if cfg.FeedbackStyle == "" {
		cfg.FeedbackStyle = d.FeedbackStyle
	}
	if cfg.ScenarioID == "" {
		cfg.ScenarioID = d.ScenarioID
	}
	if cfg.EnglishAccent == "" {
		cfg.EnglishAccent = d.EnglishAccent
	}
	if cfg.SpeechRate <= 0 {
		cfg.SpeechRate = 1.0
	}
	if cfg.Gemini.LiveModel == "" {
		cfg.Gemini.LiveModel = d.Gemini.LiveModel
	}
	if cfg.Gemini.CoachModel == "" {
		cfg.Gemini.CoachModel = d.Gemini.CoachModel
	}
	if cfg.Gemini.Voice == "" {
		cfg.Gemini.Voice = d.Gemini.Voice
	}
	if cfg.OpenAI.BaseURL == "" {
		cfg.OpenAI.BaseURL = d.OpenAI.BaseURL
	}
	if cfg.OpenAI.RealtimeModel == "" {
		cfg.OpenAI.RealtimeModel = d.OpenAI.RealtimeModel
	}
	if cfg.OpenAI.CoachModel == "" {
		cfg.OpenAI.CoachModel = d.OpenAI.CoachModel
	}
	if cfg.OpenAI.Voice == "" {
		cfg.OpenAI.Voice = d.OpenAI.Voice
	}
	if cfg.DeepSeek.BaseURL == "" {
		cfg.DeepSeek.BaseURL = d.DeepSeek.BaseURL
	}
	if cfg.DeepSeek.Model == "" {
		cfg.DeepSeek.Model = d.DeepSeek.Model
	}
	if cfg.Local.BaseURL == "" {
		cfg.Local.BaseURL = d.Local.BaseURL
	}
	if cfg.Local.LLMModel == "" {
		cfg.Local.LLMModel = d.Local.LLMModel
	}
	if cfg.Local.WhisperModel == "" {
		cfg.Local.WhisperModel = d.Local.WhisperModel
	}
	if cfg.Local.TTSVoiceEn == "" {
		cfg.Local.TTSVoiceEn = d.Local.TTSVoiceEn
	}
	if cfg.Local.TTSVoiceJa == "" {
		cfg.Local.TTSVoiceJa = d.Local.TTSVoiceJa
	}
}

func (s *Store) load() error {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return err
	}
	merged := DefaultSettings()
	if err := json.Unmarshal(raw, &merged); err != nil {
		return err
	}
	fillDefaults(&merged)
	s.settings = merged
	return nil
}

func (s *Store) Get() Settings {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.settings
}

type PreferencesPatch struct {
	Mode               *string  `json:"mode,omitempty"`
	TargetLang         *string  `json:"targetLang,omitempty"`
	Level              *string  `json:"level,omitempty"`
	FeedbackStyle      *string  `json:"feedbackStyle,omitempty"`
	EnableMentorMemory *bool    `json:"enableMentorMemory,omitempty"`
	ScenarioID         *string  `json:"scenarioId,omitempty"`
	AutoPlayReply      *bool    `json:"autoPlayReply,omitempty"`
	ShowTranslation    *bool    `json:"showTranslation,omitempty"`
	ShowReading        *bool    `json:"showReading,omitempty"`
	EnglishAccent      *string  `json:"englishAccent,omitempty"`
	SpeechRate         *float64 `json:"speechRate,omitempty"`
}

var ErrStaleOfflineDowngrade = os.ErrPermission

func (s *Store) persistLocked(next Settings) (Settings, error) {
	fillDefaults(&next)
	raw, err := json.MarshalIndent(next, "", "  ")
	if err != nil {
		return s.settings, err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return s.settings, err
	}
	if err := os.Rename(tmp, s.path); err != nil {
		_ = os.Remove(tmp)
		return s.settings, err
	}
	if next.OfflineStrict {
		if s.onlineCh != nil {
			close(s.onlineCh)
			s.onlineCh = nil
		}
	} else if s.onlineCh == nil {
		s.onlineCh = make(chan struct{})
	}
	s.settings = next
	return s.settings, nil
}

func (s *Store) Save(next Settings) (Settings, error) {
	return s.SaveGuarded(next, true)
}

// SaveGuarded prevents a stale browser tab from silently disabling an already-enabled OfflineStrict policy
// and applies tri-state credential semantics so blank form saves never overwrite or resurrect keys.
func (s *Store) SaveGuarded(next Settings, confirmExitOffline bool) (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.settings.OfflineStrict && !next.OfflineStrict {
		staleRevision := next.Revision > 0 && next.Revision < s.settings.Revision
		if !confirmExitOffline || staleRevision {
			return s.settings, ErrStaleOfflineDowngrade
		}
	}
	ResolveCredentials(&next, s.settings)
	if next.OfflineStrict {
		next.Engine = "local"
	}
	next.Revision = s.settings.Revision + 1
	return s.persistLocked(next)
}

// SetOfflineStrict updates ONLY the privacy/offline mode atomically.
func (s *Store) SetOfflineStrict(enable bool, confirmExit bool) (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.settings.OfflineStrict && !enable && !confirmExit {
		return s.settings, ErrStaleOfflineDowngrade
	}
	next := s.settings
	next.OfflineStrict = enable
	if enable {
		next.Engine = "local"
	} else if next.Engine == "local" {
		next.Engine = "auto"
	}
	next.Revision = s.settings.Revision + 1
	return s.persistLocked(next)
}

// UpdatePreferences modifies non-privacy learning preferences WITHOUT ever touching OfflineStrict, Engine, or API keys!
func (s *Store) UpdatePreferences(p PreferencesPatch) (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := s.settings
	if p.Mode != nil && *p.Mode != "" {
		next.Mode = *p.Mode
	}
	if p.TargetLang != nil && *p.TargetLang != "" {
		next.TargetLang = *p.TargetLang
	}
	if p.Level != nil && *p.Level != "" {
		next.Level = *p.Level
	}
	if p.FeedbackStyle != nil && *p.FeedbackStyle != "" {
		next.FeedbackStyle = *p.FeedbackStyle
	}
	if p.EnableMentorMemory != nil {
		next.EnableMentorMemory = *p.EnableMentorMemory
	}
	if p.ScenarioID != nil && *p.ScenarioID != "" {
		next.ScenarioID = *p.ScenarioID
	}
	if p.AutoPlayReply != nil {
		next.AutoPlayReply = *p.AutoPlayReply
	}
	if p.ShowTranslation != nil {
		next.ShowTranslation = *p.ShowTranslation
	}
	if p.ShowReading != nil {
		next.ShowReading = *p.ShowReading
	}
	if p.EnglishAccent != nil && *p.EnglishAccent != "" {
		next.EnglishAccent = *p.EnglishAccent
	}
	if p.SpeechRate != nil && *p.SpeechRate > 0 {
		next.SpeechRate = *p.SpeechRate
	}
	next.Revision = s.settings.Revision + 1
	return s.persistLocked(next)
}

func (s *Store) DataDir() string {
	return filepath.Dir(s.path)
}
