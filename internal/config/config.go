package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
)

type GeminiConfig struct {
	APIKey     string `json:"apiKey"`
	LiveModel  string `json:"liveModel"`
	CoachModel string `json:"coachModel"`
	Voice      string `json:"voice"`
}

type OpenAIConfig struct {
	APIKey        string `json:"apiKey"`
	BaseURL       string `json:"baseUrl"`
	RealtimeModel string `json:"realtimeModel"`
	CoachModel    string `json:"coachModel"`
	Voice         string `json:"voice"`
}

type DeepSeekConfig struct {
	APIKey  string `json:"apiKey"`
	BaseURL string `json:"baseUrl"`
	Model   string `json:"model"`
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
}

func NewStore(dataDir string) (*Store, error) {
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, err
	}
	s := &Store{
		path:     filepath.Join(dataDir, "config.json"),
		settings: DefaultSettings(),
	}
	_ = s.load()
	return s, nil
}

func fillDefaults(cfg *Settings) {
	d := DefaultSettings()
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

func (s *Store) Save(next Settings) (Settings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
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
	s.settings = next
	return s.settings, nil
}

func (s *Store) DataDir() string {
	return filepath.Dir(s.path)
}
