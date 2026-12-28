package live

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"

	"echotalk/internal/coach"
	"echotalk/internal/config"
	"echotalk/internal/platform"
)

var upgrader = websocket.Upgrader{
	ReadBufferSize:  16384,
	WriteBufferSize: 16384,
	CheckOrigin:     func(r *http.Request) bool { return true },
}

type clientMsg struct {
	Type          string  `json:"type"` // audio | text | end_turn | interrupt
	Data          string  `json:"data"`
	Text          string  `json:"text"`
	T0Ms          float64 `json:"t0Ms,omitempty"`
	T1Ms          float64 `json:"t1Ms,omitempty"`
	Mode          string  `json:"mode,omitempty"`
	ClientTurnSeq int64   `json:"clientTurnSeq,omitempty"`
}

type cloudSessionHandle struct {
	client *websocket.Conn
	send   func(any) error
}

type Relay struct {
	cfgStore       *config.Store
	memoryProvider func() string
	cloudMu        sync.Mutex
	cloudSessions  map[int64]cloudSessionHandle
	nextSessionSeq int64
}

func NewRelay(cfgStore *config.Store, memoryProvider func() string) *Relay {
	return &Relay{
		cfgStore:       cfgStore,
		memoryProvider: memoryProvider,
		cloudSessions:  make(map[int64]cloudSessionHandle),
	}
}

func (r *Relay) registerCloudSession(c *websocket.Conn, send func(any) error) int64 {
	r.cloudMu.Lock()
	defer r.cloudMu.Unlock()
	r.nextSessionSeq++
	id := r.nextSessionSeq
	r.cloudSessions[id] = cloudSessionHandle{client: c, send: send}
	return id
}

func (r *Relay) unregisterCloudSession(id int64) {
	r.cloudMu.Lock()
	defer r.cloudMu.Unlock()
	delete(r.cloudSessions, id)
}

// CloseCloudSessions immediately terminates all active cloud WebSocket sessions across all browser tabs
// whenever OfflineStrict is activated!
func (r *Relay) CloseCloudSessions(reason string) int {
	r.cloudMu.Lock()
	handles := make([]cloudSessionHandle, 0, len(r.cloudSessions))
	for id, h := range r.cloudSessions {
		handles = append(handles, h)
		delete(r.cloudSessions, id)
	}
	r.cloudMu.Unlock()

	for _, h := range handles {
		_ = h.send(map[string]any{"type": "closed", "reason": reason})
		_ = h.client.Close()
	}
	return len(handles)
}

func (r *Relay) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	clientConn, err := upgrader.Upgrade(w, req, nil)
	if err != nil {
		return
	}
	defer clientConn.Close()

	cfg := r.cfgStore.Get()
	q := req.URL.Query()
	provider := q.Get("provider")
	targetLang := q.Get("lang")
	if targetLang == "" {
		targetLang = cfg.TargetLang
	}
	level := q.Get("level")
	if level == "" {
		level = cfg.Level
	}
	feedbackStyle := q.Get("feedbackStyle")
	if feedbackStyle == "" {
		feedbackStyle = cfg.FeedbackStyle
	}
	scenarioID := q.Get("scenario")
	if scenarioID == "" {
		scenarioID = cfg.ScenarioID
	}

	// Strict Offline Policy: NEVER connect to any cloud live endpoint!
	if cfg.OfflineStrict || cfg.Engine == "local" || provider == "local" {
		provider = "local"
	} else if provider == "" || provider == "auto" {
		if strings.TrimSpace(cfg.Gemini.APIKey) != "" {
			provider = "gemini"
		} else if strings.TrimSpace(cfg.OpenAI.APIKey) != "" {
			provider = "openai"
		}
	}

	var writeMu sync.Mutex
	sendToClient := func(payload any) error {
		writeMu.Lock()
		defer writeMu.Unlock()
		_ = clientConn.SetWriteDeadline(time.Now().Add(10 * time.Second))
		return clientConn.WriteJSON(payload)
	}

	dialer := websocket.Dialer{
		Proxy:            platform.ProxyFunc(func() string { return r.cfgStore.Get().ProxyURL }),
		HandshakeTimeout: 15 * time.Second,
	}

	memorySummary := ""
	if cfg.EnableMentorMemory && r.memoryProvider != nil {
		memorySummary = r.memoryProvider()
	}
	sysPrompt := coach.BuildLiveSystemPrompt(targetLang, level, feedbackStyle, scenarioID, memorySummary)

	switch provider {
	case "local":
		r.runLocalLive(clientConn, sendToClient, cfg.Local, targetLang, cfg.EnglishAccent, sysPrompt)
	case "gemini":
		if strings.TrimSpace(cfg.Gemini.APIKey) == "" {
			_ = sendToClient(map[string]any{"type": "error", "error": "请先在「设置」填入 Gemini API Key 才能开启 Gemini Live 实时语音对话"})
			return
		}
		sid := r.registerCloudSession(clientConn, sendToClient)
		defer r.unregisterCloudSession(sid)
		r.runGeminiLive(clientConn, sendToClient, dialer, cfg.Gemini, sysPrompt)

	case "openai":
		if strings.TrimSpace(cfg.OpenAI.APIKey) == "" {
			_ = sendToClient(map[string]any{"type": "error", "error": "请先在「设置」填入 OpenAI API Key 才能开启 OpenAI Realtime 实时语音对话"})
			return
		}
		sid := r.registerCloudSession(clientConn, sendToClient)
		defer r.unregisterCloudSession(sid)
		r.runOpenAIRealtime(clientConn, sendToClient, dialer, cfg.OpenAI, sysPrompt)

	default:
		_ = sendToClient(map[string]any{
			"type":  "error",
			"error": "全双工实时语音模式需要配置 Gemini / OpenAI API Key，或开启「🛡 纯离线本地引擎」！",
		})
	}
}

// runLocalLive bridges browser /ws/live directly to the 100% local MLX voice server (127.0.0.1:3891/ws/live)
// with zero external network traffic and instant <150ms barge-in cancellation.
func (r *Relay) runLocalLive(clientConn *websocket.Conn, sendToClient func(any) error, lCfg config.LocalConfig, targetLang, accent, sysPrompt string) {
	base, err := coach.ValidateLoopbackBaseURL(lCfg.BaseURL)
	if err != nil {
		_ = sendToClient(map[string]any{"type": "error", "error": err.Error()})
		return
	}
	wsBase := strings.Replace(strings.Replace(base, "https://", "wss://", 1), "http://", "ws://", 1)
	localDialer := websocket.Dialer{HandshakeTimeout: 8 * time.Second, Proxy: nil}
	upstream, resp, err := localDialer.Dial(wsBase+"/ws/live", nil)
	if err != nil {
		detail := err.Error()
		if resp != nil {
			detail = fmt.Sprintf("HTTP %d: %s", resp.StatusCode, detail)
		}
		_ = sendToClient(map[string]any{
			"type":  "error",
			"error": "无法连接本机离线 MLX 语音引擎（127.0.0.1:3891）：" + detail + "。请先启动本地引擎。",
		})
		return
	}
	defer upstream.Close()

	var upMu sync.Mutex
	sendUp := func(v any) error {
		upMu.Lock()
		defer upMu.Unlock()
		return upstream.WriteJSON(v)
	}

	if err := sendUp(map[string]any{
		"type":         "setup",
		"lang":         targetLang,
		"accent":       accent,
		"systemPrompt": sysPrompt,
		"llmModel":     lCfg.LLMModel,
		"whisperModel": lCfg.WhisperModel,
		"ttsVoiceEn":   lCfg.TTSVoiceEn,
		"ttsVoiceJa":   lCfg.TTSVoiceJa,
	}); err != nil {
		_ = sendToClient(map[string]any{"type": "error", "error": "本地离线引擎初始化失败：" + err.Error()})
		return
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			_, raw, err := upstream.ReadMessage()
			if err != nil {
				_ = sendToClient(map[string]any{"type": "closed", "reason": err.Error()})
				return
			}
			var frame map[string]any
			if json.Unmarshal(raw, &frame) != nil {
				continue
			}
			_ = sendToClient(frame)
		}
	}()

	for {
		var msg clientMsg
		if err := clientConn.ReadJSON(&msg); err != nil {
			break
		}
		switch msg.Type {
		case "audio", "end_turn", "text", "interrupt":
			_ = sendUp(msg)
		}
	}
	_ = upstream.Close()
	<-done
}

func (r *Relay) runGeminiLive(clientConn *websocket.Conn, sendToClient func(any) error, dialer websocket.Dialer, gCfg config.GeminiConfig, sysPrompt string) {
	endpoint := "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=" + url.QueryEscape(strings.TrimSpace(gCfg.APIKey))
	upstream, resp, err := dialer.Dial(endpoint, nil)
	if err != nil {
		detail := err.Error()
		if resp != nil {
			detail = fmt.Sprintf("HTTP %d: %s", resp.StatusCode, detail)
		}
		_ = sendToClient(map[string]any{"type": "error", "error": "连接 Gemini Live 失败：" + detail})
		return
	}
	defer upstream.Close()

	model := gCfg.LiveModel
	if strings.Contains(strings.ToLower(model), "live-translate") || strings.Contains(strings.ToLower(model), "transcribe") {
		log.Printf("[live] redirecting non-conversational model %s -> gemini-4-live", model)
		model = "gemini-4-live"
	}
	if !strings.HasPrefix(model, "models/") {
		model = "models/" + model
	}
	voice := gCfg.Voice
	if voice == "" {
		voice = "Aoede"
	}

	setupFrame := map[string]any{
		"setup": map[string]any{
			"model": model,
			"generationConfig": map[string]any{
				"responseModalities": []string{"AUDIO"},
				"speechConfig": map[string]any{
					"voiceConfig": map[string]any{
						"prebuiltVoiceConfig": map[string]string{
							"voiceName": voice,
						},
					},
				},
			},
			"inputAudioTranscription":  map[string]any{},
			"outputAudioTranscription": map[string]any{},
			"systemInstruction": map[string]any{
				"parts": []map[string]string{{"text": sysPrompt}},
			},
		},
	}

	var upMu sync.Mutex
	sendUp := func(v any) error {
		upMu.Lock()
		defer upMu.Unlock()
		return upstream.WriteJSON(v)
	}

	if err := sendUp(setupFrame); err != nil {
		_ = sendToClient(map[string]any{"type": "error", "error": "Gemini Live 初始化失败：" + err.Error()})
		return
	}

	done := make(chan struct{})
	// Upstream -> Browser
	go func() {
		defer close(done)
		turnAudioChunks := 0
		for {
			_, raw, err := upstream.ReadMessage()
			if err != nil {
				log.Printf("[live] gemini upstream closed: %v", err)
				_ = sendToClient(map[string]any{"type": "closed", "reason": err.Error()})
				return
			}
			var frame map[string]any
			if json.Unmarshal(raw, &frame) != nil {
				continue
			}
			if _, ok := frame["setupComplete"]; ok {
				log.Printf("[live] gemini ready model=%s", model)
				_ = sendToClient(map[string]any{
					"type":             "ready",
					"provider":         "gemini",
					"model":            strings.TrimPrefix(model, "models/"),
					"inputSampleRate":  16000,
					"outputSampleRate": 24000,
				})
				continue
			}
			sc, ok := frame["serverContent"].(map[string]any)
			if !ok {
				if goAway, hasGoAway := frame["goAway"]; hasGoAway {
					log.Printf("[live] gemini goAway: %v", goAway)
				} else if errObj, hasErr := frame["error"]; hasErr {
					log.Printf("[live] gemini frame error: %v", errObj)
					_ = sendToClient(map[string]any{"type": "error", "error": fmt.Sprintf("Gemini Live 返回错误：%v", errObj)})
				}
				continue
			}
			if interrupted, _ := sc["interrupted"].(bool); interrupted {
				_ = sendToClient(map[string]any{"type": "interrupted"})
			}
			if inTrans, ok := sc["inputTranscription"].(map[string]any); ok {
				if txt, _ := inTrans["text"].(string); txt != "" {
					_ = sendToClient(map[string]any{"type": "user_transcript", "text": txt, "delta": true})
				}
			}
			if outTrans, ok := sc["outputTranscription"].(map[string]any); ok {
				if txt, _ := outTrans["text"].(string); txt != "" {
					_ = sendToClient(map[string]any{"type": "ai_transcript", "text": txt, "delta": true})
				}
			}
			if mt, ok := sc["modelTurn"].(map[string]any); ok {
				if parts, ok := mt["parts"].([]any); ok {
					for _, p := range parts {
						pm, ok := p.(map[string]any)
						if !ok {
							continue
						}
						if inline, ok := pm["inlineData"].(map[string]any); ok {
							data, _ := inline["data"].(string)
							if data != "" {
								turnAudioChunks++
								_ = sendToClient(map[string]any{
									"type":       "audio_delta",
									"data":       data,
									"sampleRate": 24000,
								})
							}
						}
					}
				}
			}
			if tc, _ := sc["turnComplete"].(bool); tc {
				log.Printf("[live] gemini turn_complete audioChunks=%d", turnAudioChunks)
				turnAudioChunks = 0
				_ = sendToClient(map[string]any{"type": "turn_complete"})
			}
		}
	}()

	// Browser -> Upstream
	for {
		var msg clientMsg
		if err := clientConn.ReadJSON(&msg); err != nil {
			break
		}
		switch msg.Type {
		case "audio":
			if msg.Data != "" {
				// Use official realtimeInput.audio format (required by gemini-4-live, gemini-3.8-live, gemini-3.1-flash-live, AND supported by gemini-2.5!)
				_ = sendUp(map[string]any{
					"realtimeInput": map[string]any{
						"audio": map[string]string{
							"mimeType": "audio/pcm;rate=16000",
							"data":     msg.Data,
						},
					},
				})
			}
		case "end_turn":
			log.Printf("[live] gemini audioStreamEnd sent")
			_ = sendUp(map[string]any{
				"realtimeInput": map[string]any{
					"audioStreamEnd": true,
				},
			})
		case "text":
			if strings.TrimSpace(msg.Text) != "" {
				_ = sendUp(map[string]any{
					"clientContent": map[string]any{
						"turns": []map[string]any{{
							"role":  "user",
							"parts": []map[string]string{{"text": msg.Text}},
						}},
						"turnComplete": true,
					},
				})
			}
		}
	}
	_ = upstream.Close()
	<-done
}

func (r *Relay) runOpenAIRealtime(clientConn *websocket.Conn, sendToClient func(any) error, dialer websocket.Dialer, oCfg config.OpenAIConfig, sysPrompt string) {
	model := oCfg.RealtimeModel
	if model == "" {
		model = "gpt-4o-realtime-preview"
	}
	wsBase := "wss://api.openai.com/v1"
	if strings.TrimSpace(oCfg.BaseURL) != "" {
		b := strings.TrimRight(oCfg.BaseURL, "/")
		b = strings.Replace(b, "https://", "wss://", 1)
		b = strings.Replace(b, "http://", "ws://", 1)
		wsBase = b
	}
	endpoint := wsBase + "/realtime?model=" + url.QueryEscape(model)
	headers := http.Header{}
	headers.Set("Authorization", "Bearer "+strings.TrimSpace(oCfg.APIKey))
	headers.Set("OpenAI-Beta", "realtime=v1")

	upstream, resp, err := dialer.Dial(endpoint, headers)
	if err != nil {
		detail := err.Error()
		if resp != nil {
			detail = fmt.Sprintf("HTTP %d: %s", resp.StatusCode, detail)
		}
		_ = sendToClient(map[string]any{"type": "error", "error": "连接 OpenAI Realtime 失败：" + detail})
		return
	}
	defer upstream.Close()

	var upMu sync.Mutex
	sendUp := func(v any) error {
		upMu.Lock()
		defer upMu.Unlock()
		return upstream.WriteJSON(v)
	}

	voice := oCfg.Voice
	if voice == "" {
		voice = "coral"
	}
	_ = sendUp(map[string]any{
		"type": "session.update",
		"session": map[string]any{
			"modalities":          []string{"text", "audio"},
			"instructions":        sysPrompt,
			"voice":               voice,
			"input_audio_format":  "pcm16",
			"output_audio_format": "pcm16",
			"input_audio_transcription": map[string]string{
				"model": "whisper-1",
			},
			"turn_detection": map[string]any{
				"type":                "server_vad",
				"threshold":           0.5,
				"prefix_padding_ms":   300,
				"silence_duration_ms": 650,
			},
		},
	})

	_ = sendToClient(map[string]any{
		"type":             "ready",
		"provider":         "openai",
		"model":            model,
		"inputSampleRate":  24000,
		"outputSampleRate": 24000,
	})

	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			_, raw, err := upstream.ReadMessage()
			if err != nil {
				_ = sendToClient(map[string]any{"type": "closed", "reason": err.Error()})
				return
			}
			var ev map[string]any
			if json.Unmarshal(raw, &ev) != nil {
				continue
			}
			evType, _ := ev["type"].(string)
			switch evType {
			case "input_audio_buffer.speech_started":
				_ = sendToClient(map[string]any{"type": "interrupted"})
			case "conversation.item.input_audio_transcription.completed":
				if tr, _ := ev["transcript"].(string); strings.TrimSpace(tr) != "" {
					_ = sendToClient(map[string]any{"type": "user_transcript", "text": strings.TrimSpace(tr), "delta": false})
				}
			case "response.audio.delta":
				if d, _ := ev["delta"].(string); d != "" {
					_ = sendToClient(map[string]any{"type": "audio_delta", "data": d, "sampleRate": 24000})
				}
			case "response.audio_transcript.delta":
				if d, _ := ev["delta"].(string); d != "" {
					_ = sendToClient(map[string]any{"type": "ai_transcript", "text": d, "delta": true})
				}
			case "response.done":
				_ = sendToClient(map[string]any{"type": "turn_complete"})
			case "error":
				errObj, _ := ev["error"].(map[string]any)
				msg, _ := errObj["message"].(string)
				if msg != "" {
					_ = sendToClient(map[string]any{"type": "error", "error": msg})
				}
			}
		}
	}()

	for {
		var msg clientMsg
		if err := clientConn.ReadJSON(&msg); err != nil {
			break
		}
		switch msg.Type {
		case "audio":
			if msg.Data != "" {
				_ = sendUp(map[string]any{
					"type":  "input_audio_buffer.append",
					"audio": msg.Data,
				})
			}
		case "end_turn":
			_ = sendUp(map[string]any{"type": "input_audio_buffer.commit"})
			_ = sendUp(map[string]any{"type": "response.create"})
		case "text":
			if strings.TrimSpace(msg.Text) != "" {
				_ = sendUp(map[string]any{
					"type": "conversation.item.create",
					"item": map[string]any{
						"type": "message",
						"role": "user",
						"content": []map[string]string{{
							"type": "input_text",
							"text": msg.Text,
						}},
					},
				})
				_ = sendUp(map[string]any{"type": "response.create"})
			}
		}
	}
	_ = upstream.Close()
	<-done
}
