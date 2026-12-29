(function () {
  const $ = (id) => document.getElementById(id);
  const { MicCapture, PCMPlayer, encodeWAV, prepareMeasurementWAV, boostPCM, makeQuietTailBase64, arrayBufferToBase64, setOfflineStrict, speakTTS, compareSelfAndTTS, stopTTS } = window.EchoAudio;

  let settings = null;
  let liveReady = false;
  let scenarios = [];
  let drillsList = [];
  let selectedDrill = null;
  let drillQuizAnswer = null;
  let drillQuizStats = { total: 0, right: 0 };
  let drillQuizId = '';
  let drillMic = new MicCapture();
  let drillRecording = false;
  let drillContextSeq = 0; // monotonic sequence invalidating in-flight acoustic responses on drill/word switch
  // Phase 2.5.1: Explicit 4-state evidence tracking + bound drillId / targetText / recordingId / server evaluationId
  let drillSpeakingState = { status: 'not_attempted', evalId: '', recordingId: '', drillId: '', skill: '', targetText: '', phonemeStatus: '', drillCategory: '' };
  let history = []; // { id, role, text, reading, romaji, zh, rubySegments, audioUrl, coachData, lang }
  let vocabList = [];
  let reflectionList = [];
  const wordLookupCache = new Map();

  // T0..T7 live latency & barge-in telemetry (exposed for reproducible automated verification)
  window.__echoLiveMetrics = window.__echoLiveMetrics || [];
  window.__echoBargeInEvents = window.__echoBargeInEvents || [];
  let liveT0Ms = 0;
  let liveT1Ms = 0;
  let liveT6Ms = 0; // first WebSocket audio_delta arrival
  let liveT7Ms = 0; // estimated actual WebAudio speaker output start (T6 + buffer + baseLatency/outputLatency)
  let liveCurrentTurnMode = 'ptt';
  let liveAwaitingFirstAudio = false;
  let liveSessionSeq = 0; // unique monotonic counter per WebSocket connection isolating turnIds & dropping late packets
  let liveActiveTurnId = '';
  const liveCancelledTurnIds = new Set();

  // Purge any legacy sync cache from older versions so NO API key ever persists in browser localStorage!
  try { localStorage.removeItem('echotalk_settings_sync_evt'); } catch (_) {}

  // Multi-tab privacy & revision synchronization (NEVER broadcasts or stores API keys or full settings!)
  const settingsSyncChannel = ('BroadcastChannel' in window) ? new BroadcastChannel('echotalk_settings_sync') : null;
  function broadcastSettingsSync(nextSettings) {
    const signal = {
      revision: nextSettings?.revision || 1,
      offlineStrict: Boolean(nextSettings?.offlineStrict),
      engine: nextSettings?.engine || 'auto',
      ts: Date.now()
    };
    try { settingsSyncChannel?.postMessage(signal); } catch (_) {}
    try { localStorage.setItem('echotalk_privacy_sync', JSON.stringify(signal)); } catch (_) {}
  }

  async function applyRemoteSettingsSync(signal) {
    if (!signal || typeof signal !== 'object') return;
    if (settings && signal.revision && settings.revision && signal.revision <= settings.revision) return;
    try {
      // Server always returns redacted settings (hasKey booleans only, zero raw API keys on wire)
      const res = await api('/api/settings');
      if (!res.settings) return;
      const incoming = res.settings;
      const becameOffline = !isOfflineStrictActive() && Boolean(incoming.offlineStrict || incoming.engine === 'local');

      // Keep call `mode` per-tab whenever this tab has an active voice session!
      const preserveLocalCallMode = (isLiveConnected || isRecordingTurn) && !becameOffline;
      const localModeSnapshot = mode;

      liveReady = Boolean(res.liveReady);
      populateSettings(incoming);
      if (preserveLocalCallMode) {
        mode = localModeSnapshot;
        settings.mode = localModeSnapshot;
        document.querySelectorAll('#mode-pills .mode-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
      }
      renderScenarios();
      updateModeBanner();
      if (becameOffline) {
        teardownActiveCloudOrBrowserAudio();
        toast('🛡 另一个标签页已开启严格纯离线模式，本页已同步离线保护并断开云端连接');
      }
    } catch (_) {}
  }
  if (settingsSyncChannel) {
    settingsSyncChannel.onmessage = (ev) => { applyRemoteSettingsSync(ev.data); };
  }
  window.addEventListener('storage', (ev) => {
    if (ev.key === 'echotalk_privacy_sync' && ev.newValue) {
      try { applyRemoteSettingsSync(JSON.parse(ev.newValue)); } catch (_) {}
    }
  });

  function isOfflineStrictActive() {
    return Boolean(settings?.offlineStrict || settings?.engine === 'local');
  }

  function syncOfflineAudioGuard() {
    setOfflineStrict(isOfflineStrictActive());
  }

  function teardownActiveCloudOrBrowserAudio() {
    stopLiveSession();
    stopTTS();
    abortActiveDrillRecording();
    if ($('shadow-modal') && !$('shadow-modal').hidden) {
      closeShadowModal();
    }
    if (recognition) {
      try { recognition.stop(); } catch (_) {}
      recognition = null;
    }
    if (shadowRecog) {
      try { shadowRecog.stop(); } catch (_) {}
      shadowRecog = null;
    }
    isRecordingTurn = false;
    $('btn-voice-main')?.classList.remove('recording');
    if ($('orb-icon')) $('orb-icon').textContent = '🎙';
    mic.stop();
  }

  // Voice runtime state
  let mode = 'turn'; // 'turn' | 'live'
  let isRecordingTurn = false;
  let isLiveConnected = false;
  let liveWS = null;
  let livePlayer = new PCMPlayer();
  let mic = new MicCapture();
  let recognition = null;
  let interimTranscript = '';
  let liveUserBubbleEl = null;
  let liveAiBubbleEl = null;
  let liveUserTextAcc = '';
  let liveAiTextAcc = '';
  let liveVoiceChunks = []; // unboosted raw measurement track!
  let livePreRoll = [];
  let liveSpeechActive = false;
  let liveSpeechFrames = 0;
  let liveSilenceFrames = 0;
  let liveGateHoldFrames = 0;
  let liveAiSpeaking = false;
  let livePttHeld = false;
  let liveSentSpeechInTurn = false;
  let liveTailSentFrames = 0;
  let liveTurnHasAiReply = false;
  let liveTurnUserFinalized = false;
  let noiseGateThreshold = 0.022; // slider 6..80 -> 0.006..0.080

  function isTypingInTextControl(el) {
    if (!el) return false;
    if (el.isContentEditable) return true;
    const tag = el.tagName;
    if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (tag === 'INPUT') {
      const t = (el.type || 'text').toLowerCase();
      return !['checkbox', 'radio', 'range', 'button', 'submit', 'reset'].includes(t);
    }
    return false;
  }

  function syncLivePttUI() {
    const pttChecked = Boolean($('chk-live-ptt')?.checked);
    const holdBtn = $('btn-live-ptt-hold');
    if (holdBtn) {
      holdBtn.hidden = !(mode === 'live' && isLiveConnected && pttChecked);
      holdBtn.classList.toggle('holding', livePttHeld);
      holdBtn.textContent = livePttHeld ? '🔴 正在收音…松开发送' : '🎙 按住说话（或空格）';
    }
    $('btn-voice-main')?.classList.toggle('ptt-active', isLiveConnected && pttChecked && livePttHeld);
    if (mode === 'live' && isLiveConnected) {
      if (pttChecked) {
        $('orb-title').textContent = livePttHeld ? '🔴 正在收音发送…松开等 AI 回复' : '实时通话已接通 · 按住空格或右侧按钮说话';
        $('orb-sub').textContent = '强防串音模式：只有按住时才送出人声，点击绿色电话结束通话';
      } else {
        $('orb-title').textContent = '实时通话中（直接开口说话，点击结束）';
        $('orb-sub').textContent = '支持随时插话打断 · 夹杂中文也能听懂';
      }
    }
  }

  function setLivePttHeld(held) {
    if (livePttHeld === held) return;
    livePttHeld = held;
    if (held) {
      livePlayer.unlock(24000);
      if (liveActiveTurnId) liveCancelledTurnIds.add(liveActiveTurnId);
      livePlayer.interrupt();
      if (liveWS && liveWS.readyState === WebSocket.OPEN) {
        liveWS.send(JSON.stringify({ type: 'interrupt' }));
      }
    }
    syncLivePttUI();
    updateMicMeter(held ? 0.05 : 0, held);
  }

  function updateMicMeter(rms, gateOpen) {
    const fill = $('mic-meter-fill');
    const pill = $('gate-state-pill');
    if (!fill || !pill) return;
    const pct = Math.min(100, Math.round((rms / 0.1) * 100));
    fill.style.width = `${pct}%`;
    fill.classList.toggle('open', gateOpen);
    pill.classList.toggle('open', gateOpen);
    if (!isLiveConnected && !isRecordingTurn) {
      pill.textContent = '待机';
    } else if (mode === 'live' && $('chk-live-ptt')?.checked) {
      pill.textContent = livePttHeld ? '🎙 收音发送中' : '按住空格/按钮说话';
    } else {
      pill.textContent = gateOpen ? '收音中' : '已过滤远声';
    }
  }

  // Shadowing modal state
  let shadowTarget = { text: '', sub: '', lang: 'en' };
  let shadowMic = new MicCapture();
  let shadowRecording = false;
  let shadowRecog = null;
  let shadowTranscript = '';

  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove('show'), 2500);
  }

  function esc(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
      ...opts
    });
    const data = await res.json();
    if (!data.ok) {
      const err = new Error(data.error || `HTTP ${res.status}`);
      err.status = res.status;
      err.payload = data;
      throw err;
    }
    return data;
  }

  function scoreClass(score) {
    if (score >= 82) return '';
    if (score >= 65) return 'mid';
    return 'low';
  }

  function animateOrb(rms) {
    const scale = 1 + Math.min(0.45, rms * 4.5);
    $('orb-ring').style.transform = `scale(${scale.toFixed(2)})`;
  }

  // ---------- Views & Scenarios ----------
  function switchView(name) {
    closeWordPopover();
    document.querySelectorAll('#main-nav .nav-item').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
    document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
    if (name === 'drills') loadDrills();
    if (name === 'vocab') loadVocab();
    if (name === 'archive') loadReflections();
    if (name === 'settings') {
      checkLocalEngineStatus(true);
      if (!settings?.offlineStrict && (settings?.gemini?.hasKey || $('set-gemini-key')?.value.trim()) && !switchView._fetchedGemini) {
        switchView._fetchedGemini = true;
        fetchGeminiModels(true);
      }
    }
  }

  function renderScenarios() {
    const cur = settings?.scenarioId || 'daily_chat';
    $('scenario-list').innerHTML = scenarios.map((sc) => `
      <button class="scenario-btn ${sc.id === cur ? 'active' : ''}" data-id="${sc.id}">
        <span style="font-size:18px;">${sc.icon}</span>
        <div>
          <div class="sc-title">${esc(sc.title)}</div>
          <div class="sc-desc">${esc(sc.description)}</div>
        </div>
      </button>
    `).join('');

    $('scenario-list').querySelectorAll('.scenario-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        settings.scenarioId = btn.dataset.id;
        renderScenarios();
        resetConversation();
        savePreferences({ scenarioId: btn.dataset.id });
      });
    });
  }

  function syncOfflinePillUI() {
    const btn = $('btn-toggle-offline');
    if (!btn || !settings) return;
    const off = Boolean(settings.offlineStrict || settings.engine === 'local');
    btn.classList.toggle('is-offline', off);
    btn.textContent = off ? '🛡 纯离线本地' : '☁️ 云端模式';
  }

  function updateModeBanner() {
    // Hard safety invariant (P0-1): NEVER display non-live UI while a Live call / mic is still active!
    if (mode !== 'live' && isLiveConnected) {
      stopLiveSession();
      return;
    }
    syncOfflinePillUI();
    const banner = $('mode-hint-banner');
    banner.classList.toggle('live-active', isLiveConnected);
    const isOffline = Boolean(settings?.offlineStrict || settings?.engine === 'local');
    if (mode === 'live') {
      if (isLiveConnected) {
        banner.innerHTML = isOffline
          ? `<span>🛡 纯离线 M5 实时语音已接通（0 Token · 零外网请求）！说话完毕即流式回应，随时可打断</span><button class="tiny-btn" id="btn-end-live-top">结束通话</button>`
          : `<span>🟢 实时全双工语音已接通！直接开口说话，随时可以打断 AI，每句结束后右侧自动生成智者剖析卡</span><button class="tiny-btn" id="btn-end-live-top">结束通话</button>`;
        $('btn-end-live-top')?.addEventListener('click', stopLiveSession);
      } else if (!liveReady) {
        banner.innerHTML = `<span>⚡ 实时语音需要开启「🛡 纯离线本地引擎」或填入 Gemini / OpenAI API Key。</span><button class="tiny-btn" id="btn-go-key">去设置 →</button>`;
        $('btn-go-key')?.addEventListener('click', () => switchView('settings'));
      } else {
        banner.innerHTML = isOffline
          ? `<span>🛡 已切入严格纯离线模式（127.0.0.1:3891 MLX Whisper + Qwen3 + Kokoro）：点击下方圆球开始 0 费用本地实时语音通话</span>`
          : `<span>⚡ 已就绪：点击下方麦克风圆球即可开启 Gemini Live / OpenAI Realtime 低延迟全双工实时口语通话</span>`;
      }
      $('orb-title').textContent = isLiveConnected ? '实时通话中（点击结束）' : (isOffline ? '点击开始纯离线实时语音通话' : '点击开始实时语音通话');
      $('orb-sub').textContent = isLiveConnected ? '支持随时插话打断 · 夹杂中文也能听懂' : (isOffline ? '本机 M5 GPU 全离线流式语音 + Praat F0 声学实测' : '端到端低延迟实时对话 + 异步波形纠音');
      syncLivePttUI();
    } else {
      const holdBtn = $('btn-live-ptt-hold');
      if (holdBtn) holdBtn.hidden = true;
      const hasAudioKey = Boolean(settings?.gemini?.hasKey || settings?.openai?.hasKey);
      banner.innerHTML = isOffline
        ? `<span>🛡 纯离线精听模式：全程本机 MLX-Whisper + Praat F0 声学测量 + 本地智者剖析（零外网请求）</span>`
        : (hasAudioKey
          ? `<span>🎧 波形精听模式已就绪：直接录音将发送无损测量音轨给 AI 听音剖析（支持中英日混说）</span>`
          : `<span>🆓 当前为免费体验模式（L0 仅文本表达分析，不虚报发音分数）；开启「🛡 纯离线本地」或填 Gemini Key 可解锁真实听音评测</span><button class="tiny-btn" id="btn-go-key">去设置 →</button>`);
      $('btn-go-key')?.addEventListener('click', () => switchView('settings'));
      $('orb-title').textContent = isRecordingTurn ? '正在录音… 再次点击发送' : '点击开麦说话（或按住空格键）';
      $('orb-sub').textContent = '大胆说英文或日语，卡壳的地方直接说中文即可';
    }
  }

  function resetConversation() {
    stopLiveSession();
    stopTTS();
    closeWordPopover();
    history = [];
    const sc = scenarios.find((s) => s.id === settings?.scenarioId) || scenarios[0];
    if (sc) {
      const isJa = settings.targetLang === 'ja';
      const starter = {
        id: 'starter',
        role: 'ai',
        text: isJa ? sc.starterJa : sc.starterEn,
        zh: isJa ? sc.starterJaZh : sc.starterEnZh,
        lang: isJa ? 'ja' : 'en'
      };
      history.push(starter);
      if (isJa) annotateBubble(starter);
    }
    renderMessages(true);
  }

  // Render clickable English words and Japanese <ruby> furigana segments inside chat bubbles
  function renderBubbleText(m, msgIdx) {
    const raw = String(m.text || '');
    if (m._placeholder) return esc(raw);

    if (Array.isArray(m.rubySegments) && m.rubySegments.length > 0) {
      return m.rubySegments.map((seg) => {
        const txt = String(seg.text || '');
        const rt = String(seg.rt || '').trim();
        const isClickable = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}A-Za-z]{1,}/u.test(txt) && !/^[、。！？「」『』・…\s,.!?]+$/.test(txt);
        const inner = rt ? `<ruby>${esc(txt)}<rt>${esc(rt)}</rt></ruby>` : esc(txt);
        if (!isClickable) return inner;
        return `<span class="word-token" data-word="${esc(txt)}" data-lang="ja" data-idx="${msgIdx}">${inner}</span>`;
      }).join('');
    }

    // Japanese without ruby yet: make kanji/katakana/hiragana runs clickable while annotation loads
    if (m.lang === 'ja' || /[\u3040-\u30FF]/.test(raw)) {
      const parts = raw.split(/([\u4E00-\u9FFF]+[\u3040-\u309F]*|[\u30A0-\u30FFー]{2,}|[A-Za-z][A-Za-z'’-]{1,})/);
      return parts.map((p) => {
        if (!p) return '';
        if (/^([\u4E00-\u9FFF]+[\u3040-\u309F]*|[\u30A0-\u30FFー]{2,})$/.test(p)) {
          return `<span class="word-token" data-word="${esc(p)}" data-lang="ja" data-idx="${msgIdx}">${esc(p)}</span>`;
        }
        if (/^[A-Za-z][A-Za-z'’-]{1,}$/.test(p)) {
          return `<span class="word-token" data-word="${esc(p)}" data-lang="en" data-idx="${msgIdx}">${esc(p)}</span>`;
        }
        return esc(p);
      }).join('');
    }

    // English / mixed: wrap every English word cleanly for instant click-to-lookup
    const parts = raw.split(/([A-Za-z][A-Za-z'’-]{1,})/);
    return parts.map((p) => {
      if (/^[A-Za-z][A-Za-z'’-]{1,}$/.test(p)) {
        return `<span class="word-token" data-word="${esc(p)}" data-lang="en" data-idx="${msgIdx}">${esc(p)}</span>`;
      }
      return esc(p);
    }).join('');
  }

  async function annotateBubble(msgObj) {
    if (!msgObj || !msgObj.text || msgObj._annotated) return;
    msgObj._annotated = true;
    try {
      const res = await api('/api/coach/annotate', {
        method: 'POST',
        body: JSON.stringify({
          text: msgObj.text,
          lang: msgObj.lang || settings?.targetLang || 'en'
        })
      });
      const r = res.result;
      if (!r) return;
      if (r.lang) msgObj.lang = r.lang;
      if (r.zh && !msgObj.zh) msgObj.zh = r.zh;
      if (r.reading) msgObj.reading = r.reading;
      if (r.romaji) msgObj.romaji = r.romaji;
      if (Array.isArray(r.rubySegments) && r.rubySegments.length > 0) {
        msgObj.rubySegments = r.rubySegments;
      }
      renderMessages();
    } catch (_) {
      // Non-blocking enrichment; never disrupt conversation
    }
  }

  function closeWordPopover() {
    const pop = $('word-popover');
    if (pop) pop.hidden = true;
  }

  async function openWordPopover(word, sentence, lang, anchorEl) {
    const pop = $('word-popover');
    if (!pop || !word) return;
    const rect = anchorEl.getBoundingClientRect();
    const popW = 320;
    let left = Math.min(window.innerWidth - popW - 12, Math.max(12, rect.left));
    let top = rect.bottom + 8;
    if (top + 250 > window.innerHeight) {
      top = Math.max(12, rect.top - 230);
    }
    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
    pop.hidden = false;

    const cacheKey = `${lang}|${word.toLowerCase()}|${sentence.slice(0, 60)}`;
    if (wordLookupCache.has(cacheKey)) {
      renderWordPopover(wordLookupCache.get(cacheKey), sentence);
      return;
    }

    pop.innerHTML = `
      <div class="wp-head">
        <div><span class="wp-word">${esc(word)}</span></div>
        <button class="mini-btn" id="wp-close">✕</button>
      </div>
      <div class="muted">🦉 智者正在结合当前语境查词…</div>
    `;
    $('wp-close')?.addEventListener('click', closeWordPopover);

    try {
      const res = await api('/api/coach/lookup', {
        method: 'POST',
        body: JSON.stringify({ word, context: sentence, lang })
      });
      wordLookupCache.set(cacheKey, res.result);
      renderWordPopover(res.result, sentence);
    } catch (err) {
      pop.innerHTML = `
        <div class="wp-head">
          <div class="wp-word">${esc(word)}</div>
          <button class="mini-btn" id="wp-close">✕</button>
        </div>
        <div style="color:var(--rose);font-size:12.5px;">查询失败：${esc(err.message)}</div>
      `;
      $('wp-close')?.addEventListener('click', closeWordPopover);
    }
  }

  function renderWordPopover(d, contextSentence) {
    const pop = $('word-popover');
    if (!pop) return;
    const lang = d.lang || 'en';
    pop.innerHTML = `
      <div class="wp-head">
        <div style="min-width:0;">
          <span class="wp-word">${esc(d.word)}</span>
          ${d.pos ? `<span class="wp-pos">${esc(d.pos)}</span>` : ''}
          ${d.reading ? `<div style="color:var(--cyan);font-size:12.5px;margin-top:2px;">【${esc(d.reading)}】</div>` : ''}
          ${d.phonetic ? `<div class="issue-ipa" style="margin-top:2px;">${esc(d.phonetic)}</div>` : ''}
        </div>
        <button class="mini-btn" id="wp-close">✕</button>
      </div>
      <div style="font-weight:700;font-size:14px;">${esc(d.meaning)}</div>
      ${d.contextNuance ? `<div class="wp-nuance">🦉 ${esc(d.contextNuance)}</div>` : ''}
      ${d.pronunciationTip ? `<div class="muted">🎯 发音：${esc(d.pronunciationTip)}</div>` : ''}
      ${d.example ? `<div class="muted" style="border-left:2px solid var(--primary);padding-left:8px;">${esc(d.example)}${d.exampleZh ? `<br>${esc(d.exampleZh)}` : ''}</div>` : ''}
      <div class="msg-actions" style="margin-top:2px;">
        <button class="tiny-btn" id="wp-speak">🔊 示范</button>
        <button class="tiny-btn" id="wp-slow">0.75x 慢读</button>
        <button class="tiny-btn" id="wp-shadow">🎙 跟读</button>
        <button class="tiny-btn" id="wp-save" style="border-color:var(--amber);color:var(--amber);">☆ 收藏</button>
      </div>
    `;
    $('wp-close')?.addEventListener('click', closeWordPopover);
    $('wp-speak')?.addEventListener('click', () => speakTTS({ text: d.reading || d.word, lang, accent: settings.englishAccent, rate: settings.speechRate }));
    $('wp-slow')?.addEventListener('click', () => speakTTS({ text: d.reading || d.word, lang, accent: settings.englishAccent, rate: settings.speechRate, slow: true }));
    $('wp-shadow')?.addEventListener('click', () => {
      closeWordPopover();
      openShadowModal(d.word, d.reading || d.phonetic || d.meaning, lang);
    });
    $('wp-save')?.addEventListener('click', async () => {
      await api('/api/vocab', {
        method: 'POST',
        body: JSON.stringify({
          word: d.word,
          lang,
          reading: d.reading || '',
          phonetic: d.phonetic || '',
          translation: d.meaning || '',
          pronunciationTip: d.pronunciationTip || d.contextNuance || '',
          contextSentence: contextSentence || d.example || '',
          contextTranslation: d.exampleZh || ''
        })
      });
      $('wp-save').textContent = '★ 已收藏';
      toast(`已收入生词本「${d.word}」`);
      loadVocab();
    });
  }

  function renderMessages(forceScroll = false) {
    const showZh = $('chk-show-zh').checked;
    const container = $('messages');
    const wasNearBottom = (container.scrollHeight - container.scrollTop - container.clientHeight) < 120;
    const prevScrollTop = container.scrollTop;
    container.innerHTML = history.map((m, idx) => {
      if (m.role === 'user') {
        const sc = m.coachData?.pronunciationScore;
        const ev = m.coachData?.evidenceLevel || '';
        const chipHtml = sc > 0
          ? `<button class="score-chip ${scoreClass(sc)} btn-inspect-coach" data-idx="${idx}">听感 ${sc} 分 · 智者剖析</button>`
          : (m.coachData ? `<button class="score-chip btn-inspect-coach" data-idx="${idx}">${ev === 'L3' ? '📈 L3 声学实测 · 智者剖析' : '🦉 查看智者剖析'}</button>` : '');
        return `
          <div class="msg user">
            <div class="bubble">${renderBubbleText(m, idx)}</div>
            <div class="msg-actions">
              ${m.audioUrl ? `<button class="tiny-btn btn-play-self" data-idx="${idx}">▶ 回放原声</button>` : ''}
              ${chipHtml}
            </div>
          </div>
        `;
      }
      return `
        <div class="msg ai">
          <div class="bubble">
            <div>${renderBubbleText(m, idx)}</div>
            ${(!m.rubySegments || m.rubySegments.length === 0) && m.reading ? `<div class="bubble-reading">${esc(m.reading)}${m.romaji ? ` · ${esc(m.romaji)}` : ''}</div>` : (m.romaji ? `<div class="bubble-reading">${esc(m.romaji)}</div>` : '')}
            ${showZh && m.zh ? `<div class="bubble-zh">${esc(m.zh)}</div>` : ''}
          </div>
          <div class="msg-actions">
            <button class="tiny-btn btn-speak-ai" data-idx="${idx}">🔊 听标准音</button>
            <button class="tiny-btn btn-speak-ai-slow" data-idx="${idx}">0.75x 慢读</button>
            <button class="tiny-btn btn-shadow-ai" data-idx="${idx}">🎙 跟读这句</button>
          </div>
        </div>
      `;
    }).join('');
    if (forceScroll || wasNearBottom) {
      container.scrollTop = container.scrollHeight;
    } else {
      container.scrollTop = prevScrollTop;
    }

    container.querySelectorAll('.word-token').forEach((el) => {
      el.addEventListener('click', (e) => {
        e.stopPropagation();
        const m = history[Number(el.dataset.idx)];
        openWordPopover(el.dataset.word, m?.text || '', el.dataset.lang || 'en', el);
      });
    });

    container.querySelectorAll('.btn-play-self').forEach((b) => {
      b.addEventListener('click', () => {
        const m = history[Number(b.dataset.idx)];
        if (m?.audioUrl) new Audio(m.audioUrl).play().catch(() => {});
      });
    });
    container.querySelectorAll('.btn-inspect-coach').forEach((b) => {
      b.addEventListener('click', () => {
        const m = history[Number(b.dataset.idx)];
        if (m?.coachData) renderCoachCard(m.coachData, m.audioUrl);
      });
    });
    container.querySelectorAll('.btn-speak-ai').forEach((b) => {
      b.addEventListener('click', () => {
        const m = history[Number(b.dataset.idx)];
        if (m) speakTTS({ text: m.text, lang: m.lang || settings.targetLang, accent: settings.englishAccent, rate: settings.speechRate });
      });
    });
    container.querySelectorAll('.btn-speak-ai-slow').forEach((b) => {
      b.addEventListener('click', () => {
        const m = history[Number(b.dataset.idx)];
        if (m) speakTTS({ text: m.text, lang: m.lang || settings.targetLang, accent: settings.englishAccent, rate: settings.speechRate, slow: true });
      });
    });
    container.querySelectorAll('.btn-shadow-ai').forEach((b) => {
      b.addEventListener('click', () => {
        const m = history[Number(b.dataset.idx)];
        if (m) openShadowModal(m.text, m.reading || m.zh || '', m.lang || settings.targetLang);
      });
    });
  }

  // ---------- Dual-Track Relative-Semitone F0 Pitch & Rhythm Canvas ----------
  function drawF0Canvas(canvas, acoustic) {
    if (!canvas || !acoustic || !Array.isArray(acoustic.userCurve)) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const W = Math.max(260, Math.round((rect.width || 320) * dpr));
    const H = Math.max(110, Math.round((rect.height || 126) * dpr));
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, W, H);
    const padL = 28 * dpr;
    const padR = 10 * dpr;
    const padT = 12 * dpr;
    const padB = 22 * dpr;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const minSt = -10;
    const maxSt = 10;
    const yOf = (st) => padT + plotH * (1 - (Math.max(minSt, Math.min(maxSt, st)) - minSt) / (maxSt - minSt));

    // Horizontal semitone grid lines (-6, 0, +6 st)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.lineWidth = 1 * dpr;
    ctx.font = `${9.5 * dpr}px ui-monospace, Menlo, monospace`;
    ctx.fillStyle = 'rgba(148, 163, 184, 0.75)';
    for (const st of [-6, 0, 6]) {
      const y = yOf(st);
      ctx.beginPath();
      ctx.setLineDash(st === 0 ? [4 * dpr, 4 * dpr] : []);
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      ctx.fillText(`${st > 0 ? '+' : ''}${st}`, 4 * dpr, y + 3 * dpr);
    }
    ctx.setLineDash([]);

    const plotCurve = (pts, color, dashed, showEnergy) => {
      if (!Array.isArray(pts) || pts.length < 2) return;
      const tMax = Math.max(0.1, pts[pts.length - 1].t || 1);
      if (showEnergy) {
        ctx.fillStyle = 'rgba(6, 182, 212, 0.16)';
        for (const p of pts) {
          const x = padL + ((p.t || 0) / tMax) * plotW;
          const bh = Math.max(1, (p.rms || 0) * 16 * dpr);
          ctx.fillRect(x, H - padB - bh + 16 * dpr, Math.max(2 * dpr, plotW / pts.length), bh);
        }
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = (dashed ? 2 : 2.5) * dpr;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.setLineDash(dashed ? [5 * dpr, 4 * dpr] : []);
      ctx.beginPath();
      let drawing = false;
      for (const p of pts) {
        if (p.st === null || p.st === undefined) {
          // Honest unvoiced gap (e.g. Japanese devoiced vowel or stop closure) — never fabricate interpolation!
          drawing = false;
          continue;
        }
        const x = padL + ((p.t || 0) / tMax) * plotW;
        const y = yOf(p.st);
        if (!drawing) {
          ctx.moveTo(x, y);
          drawing = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };

    if (Array.isArray(acoustic.refCurve) && acoustic.refCurve.length >= 2) {
      plotCurve(acoustic.refCurve, '#f59e0b', true, false);
    }
    plotCurve(acoustic.userCurve, '#06b6d4', false, true);
  }

  function renderAcousticBlockHTML(acoustic, canvasId) {
    if (!acoustic || !acoustic.available) return '';
    const vMap = {
      clear: { label: '✅ 声学节拍与走势未见明显异常', cls: 'l3' },
      review_suggested: { label: '🔍 检测到值得复听对照的声学差异', cls: 'l2' },
      insufficient_evidence: { label: '⚠ 录音证据不足，暂不做声学判定', cls: 'l0' }
    };
    const vm = vMap[acoustic.verdict] || vMap.insufficient_evidence;
    const pa = acoustic.pitchAnalysis;
    const da = acoustic.durationAnalysis;
    const subBadge = (v) => v === 'clear' ? 'l3' : (v === 'review_suggested' ? 'l2' : 'l0');
    const subLabel = (v) => v === 'clear' ? '正常' : (v === 'review_suggested' ? '建议复听' : '证据不足');

    const separateGrid = (pa || da) ? `
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px;margin-top:8px;">
        ${pa ? `
          <div style="background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:10px;padding:8px 10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
              <strong style="font-size:11.5px;color:var(--cyan);">🎵 音高走势分析（独立）</strong>
              <span class="evidence-pill ${subBadge(pa.verdict)}">${subLabel(pa.verdict)}</span>
            </div>
            <div class="muted" style="font-size:11.5px;line-height:1.45;">${esc(pa.summary || '')}</div>
            ${typeof pa.correlation === 'number' && pa.userTrend ? `<div class="muted" style="font-size:10.5px;margin-top:3px;">走向：你(${esc(pa.userTrend)}) vs 示范(${esc(pa.refTrend || '-')}) · 相关系数 r=${pa.correlation}</div>` : ''}
          </div>` : ''}
        ${da ? `
          <div style="background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:10px;padding:8px 10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
              <strong style="font-size:11.5px;color:var(--amber);">⏱ 时长节拍分析（独立）</strong>
              <span class="evidence-pill ${subBadge(da.verdict)}">${subLabel(da.verdict)}</span>
            </div>
            <div class="muted" style="font-size:11.5px;line-height:1.45;">${esc(da.summary || '')}</div>
          </div>` : ''}
      </div>` : '';

    const phonemeBanner = (acoustic.phonemeStatus === 'not_evaluated' || acoustic.phonemeNotice) ? `
      <div style="margin-top:8px;padding:8px 10px;border-radius:10px;background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.35);font-size:11.5px;color:var(--amber);line-height:1.45;">
        <strong>🔬 专项音素状态：尚未评测（not_evaluated）</strong><br>
        ${esc(acoustic.phonemeNotice || '当前 Praat 引擎仅测 F0 音高走势与时长，不自动判定辅音摩擦频谱或元音共振峰音素正误。')}
      </div>` : '';

    return `
      <div class="f0-wrap">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
          <strong style="font-size:12px;">📈 F0 相对半音语调与时长实测（L3）</strong>
          <span class="evidence-pill ${vm.cls}">${vm.label}</span>
        </div>
        <canvas class="f0-canvas" id="${canvasId}"></canvas>
        <div class="f0-legend">
          <span><i class="f0-dot user"></i>你的音高曲线（中位 ${acoustic.medianF0Hz || 0}Hz · 音域 ${acoustic.pitchRangeSt || 0} 半音）</span>
          ${acoustic.refCurve?.length ? `<span><i class="f0-dot ref"></i>母语示范（时长比 ${acoustic.durationRatio || 1}x）</span>` : ''}
          <span>时长 ${acoustic.durationMs || 0}ms · SNR ${acoustic.quality?.snrDb || 0}dB</span>
        </div>
        ${separateGrid}
        ${phonemeBanner}
        ${!pa && !da ? (acoustic.observations || []).map((o) => `<div class="muted">• ${esc(o)}</div>`).join('') : ''}
      </div>
    `;
  }

  // ---------- Sidecar Wise Mentor Deep Analysis Card ----------
  function renderCoachCard(data, selfAudioUrl) {
    const panel = $('coach-panel');
    const lang = data.detectedTargetLang || (settings.targetLang === 'ja' ? 'ja' : 'en');
    const hasNumericScore = Number(data.pronunciationScore) > 0;
    const s = Number(data.pronunciationScore) || 0;
    const acc = Number(data.accuracyScore) || s;
    const flu = Number(data.fluencyScore) || s;
    const into = Number(data.intonationScore) || s;
    const ev = data.evidenceLevel || (data.audioAnalyzed ? 'L2' : 'L0');
    const evCls = ev === 'L3' || ev === 'L4' ? 'l3' : (ev === 'L2' ? 'l2' : 'l0');
    const evLabel = data.evidenceLabel || (data.audioAnalyzed ? 'L2 真实录音多模态听感诊断' : 'L0 文本表达分析（未做听音评测）');

    const recallHtml = Array.isArray(data.recalledTargets) && data.recalledTargets.length > 0
      ? `<div class="recall-banner">🌱 延迟复现成功！你刚刚自主说出了曾卡壳的表达：${data.recalledTargets.map(esc).join('、')}</div>`
      : '';

    const sageTopHtml = (data.sageInsight || data.topPriorityFix)
      ? `<div class="coach-card sage-card">
          <h4><span>🦉 智者点拨 · 直击要害</span></h4>
          ${data.topPriorityFix ? `<div class="priority-pill">🎯 首要突破口：${esc(data.topPriorityFix)}</div>` : ''}
          ${data.sageInsight ? `<div class="sage-quote">${esc(data.sageInsight)}</div>` : ''}
        </div>`
      : '';

    const reformulateHtml = (data.naturalRewrite && (data.reformulationPrompt || (Array.isArray(data.codeSwitchFixes) && data.codeSwitchFixes.length > 0)))
      ? `<div class="reformulate-box">
          <div><strong>🔁 主动重述练习（Reformulation）</strong></div>
          <div class="muted">${esc(data.reformulationPrompt || '趁热打铁！试着完全脱掉中文，把地道目标句大声重说一遍，真正刻进肌肉记忆。')}</div>
          <div><button class="tiny-btn" id="cc-reformulate-btn" style="border-color:var(--cyan);color:var(--cyan);">🎙 脱掉中文重说这句</button></div>
        </div>`
      : '';

    const csHtml = Array.isArray(data.codeSwitchFixes) && data.codeSwitchFixes.length > 0
      ? `<div class="coach-card">
          <h4>🔄 混说中文 → 地道表达（已加入延迟复现队列）</h4>
          ${data.codeSwitchFixes.map((c) => `
            <div class="cs-item">
              <div class="cs-arrow">
                <span class="cs-zh">${esc(c.chinese)}</span>
                <span>→</span>
                <span class="cs-target">${esc(c.target)}</span>
                ${c.reading ? `<span class="issue-ipa">${esc(c.reading)}</span>` : ''}
                <button class="tiny-btn cs-speak" data-text="${esc(c.target)}" data-lang="${lang}">🔊</button>
              </div>
              ${c.explanation ? `<div class="muted">${esc(c.explanation)}</div>` : ''}
            </div>
          `).join('')}
        </div>`
      : '';

    const issuesHtml = Array.isArray(data.pronunciationIssues) && data.pronunciationIssues.length > 0
      ? `<div class="coach-card">
          <h4>🎯 逐词发音观察（点击听示范对照）</h4>
          ${data.pronunciationIssues.map((it) => `
            <div class="issue-item">
              <div class="issue-head">
                <div>
                  <span class="issue-word">${esc(it.word)}</span>
                  ${it.standard ? `<span class="issue-ipa"> ${esc(it.standard)}</span>` : ''}
                </div>
                <div style="display:flex;gap:4px;align-items:center;">
                  ${it.evidenceLevel ? `<span class="evidence-pill ${it.evidenceLevel === 'L2' || it.evidenceLevel === 'L3' ? 'l2' : 'l0'}">${it.evidenceLevel === 'L1' ? 'L1 转写猜测·不记弱项' : esc(it.evidenceLevel)}</span>` : ''}
                  ${it.issueType ? `<span class="badge-tag">${esc(it.issueType)}</span>` : ''}
                  <button class="tiny-btn issue-speak" data-text="${esc(it.word)}" data-lang="${lang}">🔊 示范</button>
                </div>
              </div>
              ${it.heardAs ? `<div class="muted">听到：${esc(it.heardAs)}</div>` : ''}
              <div>💡 ${esc(it.tip)}</div>
            </div>
          `).join('')}
        </div>`
      : '';

    const vocabHtml = Array.isArray(data.vocabSuggestions) && data.vocabSuggestions.length > 0
      ? `<div class="coach-card">
          <h4>★ 推荐收入双语生词本</h4>
          ${data.vocabSuggestions.map((v, idx) => `
            <div class="vocab-sug-row">
              <div style="min-width:0;flex:1;">
                <div style="font-weight:700;">${esc(v.word)} ${v.reading ? `<span style="color:var(--cyan);font-size:12px;">【${esc(v.reading)}】</span>` : ''}</div>
                <div class="muted">${v.phonetic ? `${esc(v.phonetic)} · ` : ''}${esc(v.translation)}</div>
              </div>
              <div style="display:flex;gap:4px;">
                <button class="tiny-btn vs-speak" data-idx="${idx}">🔊</button>
                <button class="tiny-btn vs-save" data-idx="${idx}">☆ 收藏</button>
              </div>
            </div>
          `).join('')}
        </div>`
      : '';

    const f0Html = renderAcousticBlockHTML(data.acoustic, 'cc-f0-canvas');

    panel.innerHTML = `
      ${recallHtml}
      ${sageTopHtml}
      ${reformulateHtml}

      <div class="coach-card">
        <h4>
          <span>🎧 声学与表达证据</span>
          <span class="evidence-pill ${evCls}">${esc(evLabel)}</span>
        </h4>
        ${hasNumericScore ? `
          <div class="score-row">
            <div class="score-circle ${scoreClass(s)}">${s}<small>听感参考</small></div>
            <div class="bars">
              <div class="bar-item"><span>准确度</span><div class="bar-track"><div class="bar-fill" style="width:${acc}%"></div></div><strong>${acc}</strong></div>
              <div class="bar-item"><span>流利度</span><div class="bar-track"><div class="bar-fill" style="width:${flu}%"></div></div><strong>${flu}</strong></div>
              <div class="bar-item"><span>语调</span><div class="bar-track"><div class="bar-fill" style="width:${into}%"></div></div><strong>${into}</strong></div>
            </div>
          </div>` : ''}
        ${f0Html}
        ${data.pronunciationSummary ? `<div style="font-size:13px;color:var(--text-2);">${esc(data.pronunciationSummary)}</div>` : ''}
      </div>

      ${data.naturalRewrite ? `
      <div class="coach-card">
        <h4>✨ 母语思维与双档表达精修</h4>
        <div class="rewrite-box">
          <span class="tier-tag">日常地道版</span>
          <div class="rewrite-main">${esc(data.naturalRewrite)}</div>
          ${data.naturalRewriteKana ? `<div class="rewrite-kana">${esc(data.naturalRewriteKana)}</div>` : ''}
          ${data.naturalRewriteRomaji ? `<div class="muted" style="font-family:ui-monospace,monospace;">${esc(data.naturalRewriteRomaji)}</div>` : ''}
          ${data.naturalRewriteZh ? `<div class="muted">${esc(data.naturalRewriteZh)}</div>` : ''}
        </div>
        <div class="msg-actions">
          ${selfAudioUrl ? `<button class="tiny-btn" id="cc-compare-ab" style="border-color:var(--cyan);color:var(--cyan);">🔁 原声 vs 示范连播</button>` : ''}
          ${selfAudioUrl ? `<button class="tiny-btn" id="cc-play-self">▶ 原声</button>` : ''}
          <button class="tiny-btn" id="cc-play-std">🔊 标准示范</button>
          <button class="tiny-btn" id="cc-play-slow">0.75x 慢读</button>
          <button class="tiny-btn" id="cc-shadow" style="border-color:var(--primary);color:var(--primary);">🎙 跟读</button>
        </div>

        ${data.elevatedRewrite ? `
        <div class="rewrite-box elevated">
          <span class="tier-tag elevated">优雅进阶版（母语高手）</span>
          <div class="rewrite-main">${esc(data.elevatedRewrite)}</div>
          ${data.elevatedRewriteKana ? `<div class="rewrite-kana">${esc(data.elevatedRewriteKana)}</div>` : ''}
          ${data.elevatedRewriteZh ? `<div class="muted">${esc(data.elevatedRewriteZh)}</div>` : ''}
        </div>
        <div class="msg-actions">
          <button class="tiny-btn" id="cc-play-elev">🔊 听进阶版</button>
          <button class="tiny-btn" id="cc-play-elev-slow">0.75x 慢读</button>
          <button class="tiny-btn" id="cc-shadow-elev" style="border-color:var(--amber);color:var(--amber);">🎙 跟读进阶版</button>
        </div>` : ''}

        ${(data.nuanceDiff || data.mindsetShift) ? `
        <div class="mindset-box">
          ${data.nuanceDiff ? `<div><strong style="color:var(--amber);">⚖ 语气微差：</strong>${esc(data.nuanceDiff)}</div>` : ''}
          ${data.mindsetShift ? `<div><strong style="color:var(--cyan);">🧠 思维拆解：</strong>${esc(data.mindsetShift)}</div>` : ''}
        </div>` : ''}
      </div>` : ''}

      ${csHtml}
      ${issuesHtml}
      ${vocabHtml}
    `;

    if (data.acoustic?.available) {
      requestAnimationFrame(() => drawF0Canvas($('cc-f0-canvas'), data.acoustic));
    }

    panel.querySelector('#cc-reformulate-btn')?.addEventListener('click', () => {
      const targets = (data.codeSwitchFixes || []).map((c) => c.target).filter(Boolean);
      openShadowModal(data.naturalRewrite, data.naturalRewriteKana || data.naturalRewriteZh || '', lang, targets);
    });

    panel.querySelector('#cc-compare-ab')?.addEventListener('click', async (e) => {
      const btn = e.currentTarget;
      if (btn.disabled) return;
      btn.disabled = true;
      await compareSelfAndTTS({
        selfAudioUrl,
        text: data.naturalRewrite,
        lang,
        accent: settings.englishAccent,
        rate: settings.speechRate,
        onPhase: (ph) => {
          if (ph === 'self') btn.textContent = '▶ 1/2 你的原声…';
          else if (ph === 'std') btn.textContent = '🔊 2/2 母语示范…';
          else btn.textContent = '🔁 原声 vs 示范连播';
        }
      });
      btn.disabled = false;
    });
    panel.querySelector('#cc-play-self')?.addEventListener('click', () => {
      if (selfAudioUrl) new Audio(selfAudioUrl).play().catch(() => {});
    });
    panel.querySelector('#cc-play-std')?.addEventListener('click', () => {
      speakTTS({ text: data.naturalRewrite, lang, accent: settings.englishAccent, rate: settings.speechRate });
    });
    panel.querySelector('#cc-play-slow')?.addEventListener('click', () => {
      speakTTS({ text: data.naturalRewrite, lang, accent: settings.englishAccent, rate: settings.speechRate, slow: true });
    });
    panel.querySelector('#cc-shadow')?.addEventListener('click', () => {
      openShadowModal(data.naturalRewrite, data.naturalRewriteKana || data.naturalRewriteZh || '', lang);
    });
    panel.querySelector('#cc-play-elev')?.addEventListener('click', () => {
      speakTTS({ text: data.elevatedRewrite, lang, accent: settings.englishAccent, rate: settings.speechRate });
    });
    panel.querySelector('#cc-play-elev-slow')?.addEventListener('click', () => {
      speakTTS({ text: data.elevatedRewrite, lang, accent: settings.englishAccent, rate: settings.speechRate, slow: true });
    });
    panel.querySelector('#cc-shadow-elev')?.addEventListener('click', () => {
      openShadowModal(data.elevatedRewrite, data.elevatedRewriteKana || data.elevatedRewriteZh || '', lang);
    });
    panel.querySelectorAll('.cs-speak, .issue-speak').forEach((b) => {
      b.addEventListener('click', () => {
        speakTTS({ text: b.dataset.text, lang: b.dataset.lang, accent: settings.englishAccent, rate: settings.speechRate });
      });
    });
    panel.querySelectorAll('.vs-speak').forEach((b) => {
      b.addEventListener('click', () => {
        const v = data.vocabSuggestions[Number(b.dataset.idx)];
        if (v) speakTTS({ text: v.reading || v.word, lang: v.lang || lang, accent: settings.englishAccent, rate: settings.speechRate });
      });
    });
    panel.querySelectorAll('.vs-save').forEach((b) => {
      b.addEventListener('click', async () => {
        const v = data.vocabSuggestions[Number(b.dataset.idx)];
        if (!v) return;
        await api('/api/vocab', {
          method: 'POST',
          body: JSON.stringify({
            word: v.word,
            lang: v.lang || lang,
            reading: v.reading || '',
            phonetic: v.phonetic || '',
            translation: v.translation || '',
            pronunciationTip: v.tip || '',
            contextSentence: data.naturalRewrite || '',
            contextTranslation: data.naturalRewriteZh || ''
          })
        });
        b.textContent = '★ 已收藏';
        toast(`已收藏「${v.word}」`);
        loadVocab();
      });
    });
  }

  // ---------- Mode A: Turn-Based Multimodal Audio Coach ----------
  function startBrowserRecognition(onResult) {
    // Strict Offline Policy: NEVER use browser's cloud speech recognition service when offline!
    if (settings?.offlineStrict || settings?.engine === 'local') return null;
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) return null;
    try {
      const r = new SR();
      r.continuous = true;
      r.interimResults = true;
      // Pick recognition lang cleanly while supporting mixed fallback
      r.lang = settings.targetLang === 'ja' ? 'ja-JP' : (settings.targetLang === 'en' ? 'en-US' : 'zh-CN');
      r.onresult = (ev) => {
        let text = '';
        for (let i = 0; i < ev.results.length; i++) {
          text += ev.results[i][0].transcript;
        }
        onResult(text.trim());
      };
      r.onerror = () => {};
      r.start();
      return r;
    } catch (_) {
      return null;
    }
  }

  async function toggleTurnRecording() {
    if (isRecordingTurn) {
      await finishTurnRecording();
      return;
    }
    stopTTS();
    interimTranscript = '';
    $('live-interim').hidden = false;
    $('live-interim').textContent = '正在聆听…';
    try {
      const started = await mic.start({
        targetSampleRate: 16000,
        onRMS: (rms) => {
          animateOrb(rms);
          updateMicMeter(rms, rms >= noiseGateThreshold);
        }
      });
      if (started === false || mode !== 'turn') {
        if (mode !== 'turn') mic.stop();
        $('live-interim').hidden = true;
        return;
      }
      isRecordingTurn = true;
      $('btn-voice-main').classList.add('recording');
      $('orb-icon').textContent = '⏹';
      updateModeBanner();
      recognition = startBrowserRecognition((txt) => {
        interimTranscript = txt;
        $('live-interim').textContent = txt || '正在聆听…';
      });
    } catch (err) {
      $('live-interim').hidden = true;
      toast(`无法打开麦克风：${err.message}`);
    }
  }

  async function finishTurnRecording() {
    isRecordingTurn = false;
    $('btn-voice-main').classList.remove('recording');
    $('orb-icon').textContent = '🎙';
    animateOrb(0);
    if (recognition) {
      try { recognition.stop(); } catch (_) {}
      recognition = null;
    }
    const wav = mic.stop();
    const transcript = interimTranscript.trim();
    $('live-interim').hidden = true;
    updateModeBanner();

    if ((!wav || wav.durationSec < 0.25) && !transcript) {
      toast('录音时间太短，请再试一次');
      return;
    }
    const audioUrl = wav ? URL.createObjectURL(wav.blob) : '';
    await submitCoachTurn({
      audioBase64: wav ? wav.base64 : '',
      audioMime: 'audio/wav',
      transcript,
      audioUrl
    });
  }

  async function submitCoachTurn({ audioBase64 = '', audioMime = 'audio/wav', transcript = '', audioUrl = '' }) {
    const userMsg = {
      id: `u_${Date.now()}`,
      role: 'user',
      text: transcript || '🎙 [语音消息，AI 正在听音识别与纠音…]',
      audioUrl
    };
    history.push(userMsg);
    renderMessages();

    $('coach-panel').innerHTML = `<div class="coach-card"><div class="muted">🎧 正在分析你的真实发音、混说表达并生成回复…</div></div>`;

    try {
      const res = await api('/api/coach/turn', {
        method: 'POST',
        body: JSON.stringify({
          audioBase64,
          audioMime,
          transcript,
          targetLang: settings.targetLang,
          level: settings.level,
          scenarioId: settings.scenarioId,
          feedbackStyle: settings.feedbackStyle || 'sage',
          coachOnly: false,
          history: history.slice(-8).map((h) => ({ role: h.role === 'ai' ? 'assistant' : 'user', text: h.text }))
        })
      });
      const r = res.result;
      if (r.userHeard) userMsg.text = r.userHeard;
      userMsg.coachData = r;

      if (r.aiReply) {
        const aiLang = r.detectedTargetLang || (settings.targetLang === 'ja' ? 'ja' : 'en');
        const aiMsg = {
          id: `a_${Date.now()}`,
          role: 'ai',
          text: r.aiReply,
          reading: r.aiReplyReading || '',
          romaji: r.aiReplyRomaji || '',
          zh: r.aiReplyZh || '',
          lang: aiLang
        };
        history.push(aiMsg);
        if (aiLang === 'ja') annotateBubble(aiMsg);
        if (settings.autoPlayReply !== false) {
          speakTTS({ text: r.aiReply, lang: aiLang, accent: settings.englishAccent, rate: settings.speechRate });
        }
      }
      renderMessages(true);
      renderCoachCard(r, audioUrl);
    } catch (err) {
      $('coach-panel').innerHTML = `<div class="coach-card"><div style="color:var(--rose);">${esc(err.message)}</div></div>`;
      toast(err.message);
    }
  }

  // ---------- Mode B: Real-Time Full-Duplex Live WS + Async Track B Pronunciation Coach ----------
  async function toggleLiveSession() {
    if (isLiveConnected) {
      stopLiveSession();
      return;
    }
    if (!liveReady) {
      toast('请先在「设置」填入 Gemini API Key 或 OpenAI API Key 才能开启实时语音通话');
      switchView('settings');
      return;
    }
    stopTTS();
    // Unlock speaker AudioContext synchronously inside user click gesture!
    livePlayer.unlock(24000);

    const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const isOffline = Boolean(settings.offlineStrict || settings.engine === 'local');
    const provider = isOffline ? 'local' : (settings.engine === 'openai' ? 'openai' : (settings.engine === 'gemini' ? 'gemini' : 'auto'));
    const qs = new URLSearchParams({
      provider,
      lang: settings.targetLang,
      level: settings.level,
      feedbackStyle: settings.feedbackStyle,
      scenario: settings.scenarioId
    });

    $('orb-title').textContent = '正在建立实时语音连接…';
    const mySessionSeq = ++liveSessionSeq;
    liveCancelledTurnIds.clear();
    liveActiveTurnId = '';
    const scopeTurnId = (tid) => tid ? `${mySessionSeq}:${tid}` : '';
    let sessionProvider = isOffline ? 'local' : '';
    let speechTurnSeq = 0;
    let activeCallSeq = 0;
    let activeTrackBSeq = 0;
    const pendingLocalCoach = new Map();

    const syncLocalCoachSlot = (seq, patch) => {
      if (!seq) return;
      const cur = pendingLocalCoach.get(seq) || {
        wav: null,
        audioUrl: '',
        bubble: null,
        turnId: '',
        transcript: '',
        empty: false,
        replyStarted: false,
        fired: false
      };
      Object.assign(cur, patch);
      pendingLocalCoach.set(seq, cur);
      if (!cur.fired && cur.wav && (cur.empty || (cur.turnId && cur.replyStarted))) {
        cur.fired = true;
        pendingLocalCoach.delete(seq);
        if (cur.empty) {
          if (cur.bubble && cur.bubble._placeholder) {
            cur.bubble.text = '🎙 [未检测到清晰人声，可点下方回放检查麦克风]';
            cur.bubble._placeholder = false;
            renderMessages();
          }
          return;
        }
        runTrackBCoach(cur.wav, cur.transcript, cur.bubble, cur.audioUrl, cur.turnId);
      }
    };

    const ws = new WebSocket(`${wsProto}//${location.host}/ws/live?${qs.toString()}`);
    liveWS = ws;
    liveUserTextAcc = '';
    liveAiTextAcc = '';
    liveUserBubbleEl = null;
    liveAiBubbleEl = null;
    liveVoiceChunks = [];
    livePreRoll = [];
    liveSpeechActive = false;
    liveSpeechFrames = 0;
    liveSilenceFrames = 0;
    liveGateHoldFrames = 0;
    liveSentSpeechInTurn = false;
    liveTailSentFrames = 0;
    liveTurnHasAiReply = false;
    liveTurnUserFinalized = false;
    liveAiSpeaking = false;
    livePlayer.onPlayingChange = (playing) => { liveAiSpeaking = playing; };

    ws.onmessage = async (ev) => {
      if (mySessionSeq !== liveSessionSeq || liveWS !== ws) return;
      const msg = JSON.parse(ev.data);
      if (msg.type === 'ready') {
        if (mode !== 'live' || mySessionSeq !== liveSessionSeq || liveWS !== ws) {
          stopLiveSession();
          return;
        }
        isLiveConnected = true;
        sessionProvider = msg.provider || sessionProvider;
        $('btn-voice-main').classList.add('live-on');
        $('orb-icon').textContent = '📞';
        updateModeBanner();
        if (!isLiveConnected || mySessionSeq !== liveSessionSeq || liveWS !== ws) return;
        toast(`已接通 ${msg.provider === 'local' ? '🛡 本机纯离线 MLX' : (msg.provider === 'gemini' ? 'Gemini Live' : 'OpenAI Realtime')}（${msg.model || ''}）实时语音！`);

        try {
          const started = await mic.start({
            targetSampleRate: msg.inputSampleRate || 16000,
            onPCM: (int16, _b64, rms) => {
              if (!isLiveConnected || mySessionSeq !== liveSessionSeq || liveWS !== ws) return;
              const pttRequired = Boolean($('chk-live-ptt')?.checked);
              const effThresh = liveAiSpeaking ? Math.min(0.095, noiseGateThreshold * 1.45) : noiseGateThreshold;

              // DUAL-TRACK SEPARATION:
              // 1) Call track: gentle 2.2x boost for clear conversational voice transmission
              // 2) Measurement track: raw unboosted, unclipped int16 preserved for accurate Praat F0 & acoustic scoring!
              const boosted = boostPCM(int16, 2.2);
              const boostedB64 = arrayBufferToBase64(boosted.buffer);

              // Maintain 3-frame (~240ms) pre-roll ring buffer (stores BOTH call b64 and raw unboosted int16)
              livePreRoll.push({ rawInt16: int16, b64: boostedB64 });
              if (livePreRoll.length > 3) livePreRoll.shift();

              let gateOpen = false;
              if (pttRequired) {
                gateOpen = livePttHeld;
                if (gateOpen) liveT0Ms = performance.now();
              } else if (rms >= effThresh) {
                gateOpen = true;
                liveT0Ms = performance.now();
                liveGateHoldFrames = 6; // ~480ms smooth tail between words (reduced from 640ms for snappier hands-free T0->T6)
              } else if (liveGateHoldFrames > 0) {
                gateOpen = true;
                liveGateHoldFrames--;
              }

              updateMicMeter(rms, gateOpen);
              animateOrb(gateOpen ? rms : 0);

              if (ws.readyState === WebSocket.OPEN) {
                if (gateOpen) {
                  // Fresh speech turn onset: assign a shared monotonic turn seq for Call track + Track B!
                  if (!liveSpeechActive && !liveSentSpeechInTurn) {
                    const nextSeq = ++speechTurnSeq;
                    activeCallSeq = nextSeq;
                    activeTrackBSeq = nextSeq;
                  }
                  if (!liveSpeechActive) {
                    if (liveTurnHasAiReply || liveTurnUserFinalized) {
                      liveUserBubbleEl = null;
                      liveUserTextAcc = '';
                      liveAiBubbleEl = null;
                      liveAiTextAcc = '';
                      liveTurnHasAiReply = false;
                      liveTurnUserFinalized = false;
                    }
                    if (liveAiSpeaking) {
                      const tInt = performance.now();
                      if (liveActiveTurnId) liveCancelledTurnIds.add(liveActiveTurnId);
                      livePlayer.interrupt();
                      ws.send(JSON.stringify({ type: 'interrupt' }));
                      window.__echoBargeInEvents.push({
                        ts: tInt,
                        localStopMs: Number((performance.now() - tInt).toFixed(2)),
                        remainingSources: livePlayer.activeSourceCount()
                      });
                    }
                    if (livePreRoll.length > 1) {
                      for (let i = 0; i < livePreRoll.length - 1; i++) {
                        ws.send(JSON.stringify({ type: 'audio', data: livePreRoll[i].b64 }));
                        liveVoiceChunks.push(livePreRoll[i].rawInt16);
                      }
                    }
                  }
                  ws.send(JSON.stringify({ type: 'audio', data: boostedB64 }));
                  liveSentSpeechInTurn = true;
                  liveTailSentFrames = 0;
                } else if (liveSentSpeechInTurn) {
                  // Send a brief natural silence tail (160ms for PTT, 240ms for hands-free), then explicitly signal end_turn with T0/T1!
                  const tailTarget = pttRequired ? 2 : 3;
                  if (liveTailSentFrames < tailTarget) {
                    ws.send(JSON.stringify({ type: 'audio', data: makeQuietTailBase64(int16.length) }));
                    liveTailSentFrames++;
                  } else {
                    liveT1Ms = performance.now();
                    liveT6Ms = 0;
                    liveT7Ms = 0;
                    liveCurrentTurnMode = pttRequired ? 'ptt' : 'handsfree';
                    liveAwaitingFirstAudio = true;
                    const callSeqToSend = activeCallSeq || (++speechTurnSeq);
                    if (!activeTrackBSeq) activeTrackBSeq = callSeqToSend;
                    activeCallSeq = 0;
                    ws.send(JSON.stringify({
                      type: 'end_turn',
                      t0Ms: Number(liveT0Ms.toFixed(1)),
                      t1Ms: Number(liveT1Ms.toFixed(1)),
                      mode: liveCurrentTurnMode,
                      clientTurnSeq: callSeqToSend
                    }));
                    liveSentSpeechInTurn = false;
                    liveTailSentFrames = 0;
                  }
                }
              }

              // Track B local VAD + immediate user turn bubble guarantee (records UNCLIPPED RAW measurement track!)
              if (gateOpen) {
                liveSpeechActive = true;
                liveSpeechFrames++;
                liveSilenceFrames = 0;
                liveVoiceChunks.push(int16);
                if (liveSpeechFrames === 2 && !liveUserBubbleEl) {
                  liveUserBubbleEl = {
                    id: `lu_${Date.now()}`,
                    role: 'user',
                    text: '🎙 正在聆听你说的话…',
                    _placeholder: true
                  };
                  history.push(liveUserBubbleEl);
                  renderMessages(true);
                }
              } else if (liveSpeechActive) {
                liveSilenceFrames++;
                const finalizeFrames = pttRequired ? 2 : 6;
                if (sessionProvider === 'local' ? !liveSentSpeechInTurn : liveSilenceFrames >= finalizeFrames) {
                  const activeFrames = liveSpeechFrames;
                  const chunks = liveVoiceChunks;
                  const finSeq = activeTrackBSeq;
                  activeTrackBSeq = 0;
                  liveVoiceChunks = [];
                  liveSpeechActive = false;
                  liveSpeechFrames = 0;
                  liveSilenceFrames = 0;
                  liveTurnUserFinalized = true;
                  if (activeFrames >= 4 && chunks.length >= 4) {
                    const wav = prepareMeasurementWAV(chunks, msg.inputSampleRate || 16000);
                    if (wav.durationSec >= 0.35) {
                      const audioUrl = URL.createObjectURL(wav.blob);
                      if (!liveUserBubbleEl) {
                        liveUserBubbleEl = {
                          id: `lu_${Date.now()}`,
                          role: 'user',
                          text: '🎙 正在识别你说的话…',
                          _placeholder: true
                        };
                        history.push(liveUserBubbleEl);
                      } else if (liveUserBubbleEl._placeholder) {
                        liveUserBubbleEl.text = '🎙 正在识别你说的话…';
                      }
                      liveUserBubbleEl.audioUrl = audioUrl;
                      renderMessages(true);
                      if (sessionProvider === 'local' && finSeq > 0) {
                        // P0-2: Defer local sidecar coaching until /ws/live completes single ASR & starts spoken audio!
                        syncLocalCoachSlot(finSeq, { wav, audioUrl, bubble: liveUserBubbleEl });
                      } else {
                        runTrackBCoach(wav, liveUserTextAcc, liveUserBubbleEl, audioUrl, '');
                      }
                    }
                  } else if (liveUserBubbleEl && liveUserBubbleEl._placeholder) {
                    // Remove tiny accidental noise tap bubble
                    const idx = history.indexOf(liveUserBubbleEl);
                    if (idx !== -1) history.splice(idx, 1);
                    liveUserBubbleEl = null;
                    renderMessages();
                  }
                }
              }
            }
          });
          if (started === false) return;
          if (!isLiveConnected || mySessionSeq !== liveSessionSeq || liveWS !== ws) {
            if (mySessionSeq === liveSessionSeq) mic.stop();
            return;
          }
        } catch (micErr) {
          toast(`麦克风开启失败：${micErr.message}`);
          stopLiveSession();
        }
      } else if (msg.type === 'audio_delta') {
        const stid = scopeTurnId(msg.turnId);
        if (stid && liveCancelledTurnIds.has(stid)) return;
        if (stid) liveActiveTurnId = stid;
        const firstPacket = liveAwaitingFirstAudio;
        if (firstPacket) {
          liveT6Ms = performance.now();
          liveAwaitingFirstAudio = false;
        }
        const playMeta = livePlayer.pushBase64PCM(msg.data, msg.sampleRate || 24000);
        if (firstPacket) {
          liveT7Ms = Number((liveT6Ms + (playMeta?.outputDelayMs || 0)).toFixed(1));
        }
        if (firstPacket && sessionProvider === 'local' && msg.clientTurnSeq) {
          syncLocalCoachSlot(msg.clientTurnSeq, { turnId: msg.turnId || '', replyStarted: true });
        }
      } else if (msg.type === 'metrics') {
        const stid = scopeTurnId(msg.turnId);
        if (stid && liveCancelledTurnIds.has(stid)) return;
        const entry = {
          ...msg,
          t0Ms: liveT0Ms,
          t1Ms: liveT1Ms,
          t6Ms: liveT6Ms,
          t7Ms: liveT7Ms,
          vadHoldMs: liveT1Ms && liveT0Ms ? Number((liveT1Ms - liveT0Ms).toFixed(1)) : 0,
          t6MinusT1Ms: liveT6Ms && liveT1Ms ? Number((liveT6Ms - liveT1Ms).toFixed(1)) : 0,
          t6MinusT0Ms: liveT6Ms && liveT0Ms ? Number((liveT6Ms - liveT0Ms).toFixed(1)) : 0,
          t7MinusT1Ms: liveT7Ms && liveT1Ms ? Number((liveT7Ms - liveT1Ms).toFixed(1)) : 0,
          t7MinusT0Ms: liveT7Ms && liveT0Ms ? Number((liveT7Ms - liveT0Ms).toFixed(1)) : 0
        };
        window.__echoLiveMetrics.push(entry);
      } else if (msg.type === 'interrupted') {
        const tInt = performance.now();
        const stid = scopeTurnId(msg.interruptedTurnId);
        if (stid) liveCancelledTurnIds.add(stid);
        else if (liveActiveTurnId) liveCancelledTurnIds.add(liveActiveTurnId);
        livePlayer.interrupt();
        window.__echoBargeInEvents.push({
          ts: tInt,
          serverCancelAckMs: msg.cancelAckMs ?? null,
          localStopMs: Number((performance.now() - tInt).toFixed(2)),
          remainingSources: livePlayer.activeSourceCount()
        });
      } else if (msg.type === 'user_transcript') {
        if (msg.empty) {
          if (sessionProvider === 'local' && msg.clientTurnSeq) {
            syncLocalCoachSlot(msg.clientTurnSeq, { turnId: msg.turnId || '', empty: true, replyStarted: true });
          }
          return;
        }
        liveUserTextAcc = msg.delta ? (liveUserTextAcc + msg.text) : msg.text;
        const clean = liveUserTextAcc.trim();
        const boundSlot = (sessionProvider === 'local' && msg.clientTurnSeq) ? pendingLocalCoach.get(msg.clientTurnSeq) : null;
        const targetBubble = boundSlot?.bubble || liveUserBubbleEl;
        if (clean) {
          if (!targetBubble) {
            liveUserBubbleEl = { id: `lu_${Date.now()}`, role: 'user', text: clean };
            const aiIdx = liveAiBubbleEl ? history.indexOf(liveAiBubbleEl) : -1;
            if (aiIdx !== -1) {
              history.splice(aiIdx, 0, liveUserBubbleEl);
            } else {
              history.push(liveUserBubbleEl);
            }
          } else {
            targetBubble.text = clean;
            targetBubble._placeholder = false;
          }
          renderMessages(true);
        }
        if (sessionProvider === 'local' && msg.clientTurnSeq) {
          syncLocalCoachSlot(msg.clientTurnSeq, {
            turnId: msg.turnId || '',
            transcript: clean,
            bubble: targetBubble || liveUserBubbleEl
          });
        }
        $('live-interim').hidden = false;
        $('live-interim').textContent = `你：${clean}`;
      } else if (msg.type === 'ai_transcript') {
        const stid = scopeTurnId(msg.turnId);
        if (stid && liveCancelledTurnIds.has(stid)) return;
        if (stid) liveActiveTurnId = stid;
        // Keep liveUserBubbleEl intact so any trailing inputTranscription fragments still merge into the user bubble BEFORE this AI reply!
        liveTurnHasAiReply = true;
        $('live-interim').hidden = true;
        liveAiTextAcc += msg.text;
        if (!liveAiBubbleEl) {
          const obj = { id: `la_${Date.now()}`, role: 'ai', text: liveAiTextAcc, lang: settings.targetLang === 'ja' ? 'ja' : 'en' };
          history.push(obj);
          liveAiBubbleEl = obj;
        } else {
          liveAiBubbleEl.text = liveAiTextAcc;
        }
        renderMessages();
      } else if (msg.type === 'turn_complete') {
        if (sessionProvider === 'local' && msg.clientTurnSeq) {
          syncLocalCoachSlot(msg.clientTurnSeq, {
            turnId: msg.turnId || '',
            empty: Boolean(msg.empty),
            replyStarted: true
          });
        }
        const completedAi = liveAiBubbleEl;
        liveAiBubbleEl = null;
        liveAiTextAcc = '';
        liveActiveTurnId = '';
        if (!liveSpeechActive) {
          liveTurnUserFinalized = true;
        }
        // Automatically enrich completed Live AI reply with Chinese translation & Japanese <ruby> furigana!
        if (completedAi && completedAi.text) {
          annotateBubble(completedAi);
        }
      } else if (msg.type === 'error') {
        toast(msg.error);
        stopLiveSession();
      } else if (msg.type === 'closed') {
        stopLiveSession();
      }
    };

    ws.onerror = () => {
      toast('实时语音连接出错，请检查 API Key 或网络代理');
      stopLiveSession();
    };
  }

  async function runTrackBCoach(wav, transcriptHint, targetUserMsg, existingAudioUrl, liveTurnId = '') {
    const audioUrl = existingAudioUrl || URL.createObjectURL(wav.blob);
    const panel = $('coach-panel');
    const statusCard = document.createElement('div');
    if (panel) {
      panel.querySelector('#trackb-status')?.remove();
      statusCard.id = 'trackb-status';
      statusCard.className = 'coach-card';
      statusCard.innerHTML = '<div class="muted">🎧 正在听音逐词分析你刚说的话…</div>';
      panel.prepend(statusCard);
    }
    try {
      const res = await api('/api/coach/turn', {
        method: 'POST',
        body: JSON.stringify({
          audioBase64: wav.base64,
          audioMime: 'audio/wav',
          transcript: transcriptHint || '',
          liveTurnId: liveTurnId || '',
          targetLang: settings.targetLang,
          level: settings.level,
          feedbackStyle: settings.feedbackStyle || 'sage',
          scenarioId: settings.scenarioId,
          coachOnly: true
        })
      });
      let bubble = targetUserMsg;
      if (!bubble) {
        for (let i = history.length - 1; i >= 0; i--) {
          if (history[i].role === 'user') {
            bubble = history[i];
            break;
          }
        }
      }
      if (!bubble) {
        bubble = {
          id: `lu_${Date.now()}`,
          role: 'user',
          text: res.result.userHeard || '🎙 [语音消息]'
        };
        history.push(bubble);
      }
      bubble.audioUrl = audioUrl;
      bubble.coachData = res.result;
      if (res.result.userHeard && (bubble._placeholder || !bubble.text || bubble.text.startsWith('🎙'))) {
        bubble.text = res.result.userHeard;
        bubble._placeholder = false;
      } else if (bubble._placeholder) {
        bubble.text = transcriptHint || '🎙 [未检测到清晰人声，可点下方回放检查麦克风]';
        bubble._placeholder = false;
      }
      renderMessages();
      if (statusCard.isConnected) renderCoachCard(res.result, audioUrl);
    } catch (err) {
      if (statusCard.isConnected) {
        statusCard.innerHTML = `<div style="color:var(--amber);font-size:12.5px;">⚠ 侧栏纠音暂未完成：${esc(err?.message || '请求超时')}（不影响左侧实时语音对话）</div>`;
      }
      if (targetUserMsg && targetUserMsg._placeholder) {
        targetUserMsg.text = transcriptHint || '🎙 [语音已发送]';
        targetUserMsg._placeholder = false;
        renderMessages();
      }
    }
  }

  function stopLiveSession() {
    liveSessionSeq++;
    liveCancelledTurnIds.clear();
    liveActiveTurnId = '';
    isLiveConnected = false;
    $('btn-voice-main').classList.remove('live-on', 'ptt-active');
    $('orb-icon').textContent = '🎙';
    $('live-interim').hidden = true;
    animateOrb(0);
    livePlayer.interrupt();
    mic.stop();
    if (liveWS) {
      try { liveWS.close(); } catch (_) {}
      liveWS = null;
    }
    liveAiBubbleEl = null;
    liveUserBubbleEl = null;
    liveTurnHasAiReply = false;
    liveTurnUserFinalized = false;
    livePttHeld = false;
    syncLivePttUI();
    updateMicMeter(0, false);
    updateModeBanner();
  }

  // ---------- Dedicated Shadowing & Reformulation Modal ----------
  function openShadowModal(text, sub, lang, reformulateTargets = [], reading = '') {
    const cleanSub = String(sub || '').trim();
    const inferredReading = reading || ((lang === 'ja' && /^[ぁ-んァ-ヶー・\s。、！？!?]+$/u.test(cleanSub)) ? cleanSub : '');
    shadowTarget = { text, sub, reading: inferredReading, lang: lang === 'ja' ? 'ja' : 'en', reformulateTargets };
    $('shadow-ref-text').textContent = text;
    $('shadow-ref-sub').textContent = sub || '';
    $('shadow-result').hidden = true;
    $('shadow-modal').hidden = false;
  }

  function closeShadowModal() {
    shadowRecording = false;
    shadowMic.stop();
    if (shadowRecog) { try { shadowRecog.stop(); } catch (_) {} shadowRecog = null; }
    $('shadow-modal').hidden = true;
  }

  async function toggleShadowRecord() {
    const btn = $('btn-shadow-record');
    if (!shadowRecording) {
      stopTTS();
      shadowTranscript = '';
      const started = await shadowMic.start({ targetSampleRate: 16000 });
      if (started === false || $('shadow-modal').hidden) {
        if ($('shadow-modal').hidden) shadowMic.stop();
        return;
      }
      shadowRecording = true;
      btn.textContent = '⏹ 点击结束并评分';
      shadowRecog = startBrowserRecognition((t) => { shadowTranscript = t; });
      return;
    }
    shadowRecording = false;
    btn.textContent = '🎙 重新跟读录音';
    if (shadowRecog) { try { shadowRecog.stop(); } catch (_) {} shadowRecog = null; }
    const wav = shadowMic.stop();
    if (!wav || wav.durationSec < 0.25) return toast('录音时间太短');

    const selfUrl = URL.createObjectURL(wav.blob);
    const out = $('shadow-result');
    out.hidden = false;
    out.innerHTML = '<div class="muted">正在听音对比评分…</div>';
    try {
      const res = await api('/api/coach/shadow', {
        method: 'POST',
        body: JSON.stringify({
          targetSentence: shadowTarget.text,
          targetReading: shadowTarget.reading || '',
          targetLang: shadowTarget.lang,
          audioBase64: wav.base64,
          audioMime: 'audio/wav',
          transcript: shadowTranscript
        })
      });
      const r = res.result;
      const headLabel = r.score > 0
        ? `${r.passed ? '🎉 跟读通关' : '💪 继续打磨'} · ${r.score} 分`
        : (r.passed ? '✅ 内容与声学节拍达标' : (r.contentStatus === 'mismatch' ? '❌ 朗读内容不一致' : (r.evidenceLevel === 'L3' ? '🔍 请对照曲线与内容微调' : '🎧 已录下原声（L1）')));
      const dimHtml = (r.contentStatus || r.prosodyStatus || r.phonemeStatus) ? `
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin:6px 0;">
          <span class="evidence-pill ${r.contentStatus === 'matched' ? 'l3' : 'l0'}">内容一致性：${r.contentStatus === 'matched' ? '✅ 匹配' : (r.contentStatus === 'mismatch' ? `❌ 识别为「${esc(r.heardAs || '')}」` : '⚠ 未识别清')}</span>
          <span class="evidence-pill ${r.prosodyStatus === 'clear' ? 'l3' : (r.prosodyStatus === 'review_suggested' ? 'l2' : 'l0')}">音高与节奏：${r.prosodyStatus === 'clear' ? '✅ 未见明显异常' : (r.prosodyStatus === 'review_suggested' ? '🔍 建议复听' : '⚠ 证据不足')}</span>
          <span class="evidence-pill l0">专项音素：暂未评测</span>
        </div>` : '';
      out.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <strong style="font-size:16px;color:${r.passed ? 'var(--green)' : 'var(--amber)'};">${headLabel}</strong>
          <div style="display:flex;gap:6px;">
            <button class="tiny-btn" id="sh-compare-ab" style="border-color:var(--cyan);color:var(--cyan);">🔁 原声 vs 示范连播</button>
            <button class="tiny-btn" id="sh-play-self">▶ 听原声</button>
          </div>
        </div>
        ${r.evidenceLabel ? `<div class="muted">${esc(r.evidenceLabel)}</div>` : ''}
        ${dimHtml}
        ${renderAcousticBlockHTML(r.acoustic, 'sh-f0-canvas')}
        <div style="font-size:13px;">${esc(r.feedback)}</div>
        ${(r.issues || []).map((it) => `
          <div class="issue-item">
            <div><strong>${esc(it.word)}</strong> <span class="issue-ipa">${esc(it.standard || '')}</span></div>
            <div class="muted">${esc(it.tip)}</div>
          </div>
        `).join('')}
      `;
      if (r.acoustic?.available) {
        requestAnimationFrame(() => drawF0Canvas($('sh-f0-canvas'), r.acoustic));
      }
      $('sh-play-self')?.addEventListener('click', () => new Audio(selfUrl).play().catch(() => {}));
      $('sh-compare-ab')?.addEventListener('click', () => {
        compareSelfAndTTS({ selfAudioUrl: selfUrl, text: shadowTarget.text, lang: shadowTarget.lang, accent: settings.englishAccent, rate: settings.speechRate });
      });
      // Advance Reformulation stage ONLY when user actually spoke the target expression!
      if (Array.isArray(shadowTarget.reformulateTargets) && shadowTarget.reformulateTargets.length > 0) {
        const spokenText = (r.heardAs || shadowTranscript || '').trim();
        let matchedCount = 0;
        for (const t of shadowTarget.reformulateTargets) {
          try {
            const rfRes = await api('/api/profile/reformulate', {
              method: 'POST',
              body: JSON.stringify({ lang: shadowTarget.lang, target: t, spokenTranscript: spokenText })
            });
            if (rfRes.reformulated) matchedCount++;
          } catch (_) {}
        }
        if (matchedCount > 0) {
          toast('🔁 主动重述验证通过！已进入你的间隔复现档案');
        } else {
          toast('💡 录音中尚未识别到目标表达，请完整说出地道句后再试一次（未误记已重述）');
        }
      }
    } catch (err) {
      out.innerHTML = `<div style="color:var(--rose);">${esc(err.message)}</div>`;
    }
  }

  // ---------- Vocab Notebook ----------
  async function loadVocab() {
    const res = await api('/api/vocab');
    vocabList = res.words || [];
    $('vocab-badge').textContent = String(vocabList.length);
    renderVocab();
  }

  function renderVocab() {
    const q = $('vocab-search').value.trim().toLowerCase();
    const lf = $('vocab-lang-filter').value;
    const sf = $('vocab-status-filter').value;

    const list = vocabList.filter((w) => {
      if (lf !== 'all' && w.lang !== lf) return false;
      if (sf === 'learning' && w.mastered) return false;
      if (sf === 'mastered' && !w.mastered) return false;
      if (!q) return true;
      return [w.word, w.reading, w.phonetic, w.translation, w.pronunciationTip, w.contextSentence].join(' ').toLowerCase().includes(q);
    });

    const grid = $('vocab-grid');
    if (list.length === 0) {
      grid.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;">还没有收藏的口语词条，对话中遇到好表达点「☆ 收藏」即可积累到这里。</div>`;
      return;
    }

    grid.innerHTML = list.map((w) => `
      <article class="v-card ${w.mastered ? 'mastered' : ''}">
        <div style="display:flex;justify-content:space-between;gap:8px;align-items:flex-start;">
          <div>
            <div style="font-size:16px;font-weight:800;">${w.lang === 'ja' ? '🇯🇵' : '🇬🇧'} ${esc(w.word)} ${w.reading ? `<span style="color:var(--cyan);font-size:13px;">【${esc(w.reading)}】</span>` : ''}</div>
            ${w.phonetic ? `<div class="issue-ipa">${esc(w.phonetic)}</div>` : ''}
          </div>
          <div style="display:flex;gap:4px;">
            <button class="tiny-btn v-sp" data-id="${w.id}">🔊</button>
            <button class="tiny-btn v-sl" data-id="${w.id}">慢</button>
            <button class="tiny-btn v-sh" data-id="${w.id}">🎙</button>
            <button class="tiny-btn v-ms" data-id="${w.id}">${w.mastered ? '✅' : '○'}</button>
            <button class="tiny-btn v-dl" data-id="${w.id}">🗑</button>
          </div>
        </div>
        <div style="font-weight:700;">${esc(w.translation)}</div>
        ${w.pronunciationTip ? `<div class="muted">💡 ${esc(w.pronunciationTip)}</div>` : ''}
        ${w.contextSentence ? `<div class="muted" style="border-left:2px solid var(--primary);padding-left:8px;">${esc(w.contextSentence)}<br>${esc(w.contextTranslation || '')}</div>` : ''}
      </article>
    `).join('');

    grid.querySelectorAll('.v-sp').forEach((b) => b.addEventListener('click', () => {
      const w = vocabList.find((x) => x.id === b.dataset.id);
      if (w) speakTTS({ text: w.reading || w.word, lang: w.lang, accent: settings.englishAccent, rate: settings.speechRate });
    }));
    grid.querySelectorAll('.v-sl').forEach((b) => b.addEventListener('click', () => {
      const w = vocabList.find((x) => x.id === b.dataset.id);
      if (w) speakTTS({ text: w.reading || w.word, lang: w.lang, accent: settings.englishAccent, rate: settings.speechRate, slow: true });
    }));
    grid.querySelectorAll('.v-sh').forEach((b) => b.addEventListener('click', () => {
      const w = vocabList.find((x) => x.id === b.dataset.id);
      if (w) openShadowModal(w.word, w.reading || w.translation, w.lang);
    }));
    grid.querySelectorAll('.v-ms').forEach((b) => b.addEventListener('click', async () => {
      const w = vocabList.find((x) => x.id === b.dataset.id);
      if (!w) return;
      await api('/api/vocab', { method: 'PATCH', body: JSON.stringify({ id: w.id, mastered: !w.mastered }) });
      loadVocab();
    }));
    grid.querySelectorAll('.v-dl').forEach((b) => b.addEventListener('click', async () => {
      await api(`/api/vocab?id=${encodeURIComponent(b.dataset.id)}`, { method: 'DELETE' });
      loadVocab();
    }));
  }

  function syncModelSelect(selectEl, inputEl, items) {
    const curVal = inputEl.value.trim();
    const list = [...items];
    if (curVal && !list.some((m) => m.id === curVal)) {
      list.unshift({ id: curVal, displayName: `${curVal}（当前已选）` });
    }
    selectEl.innerHTML = list
      .map((m) => `<option value="${esc(m.id)}">${esc(m.id)}${m.displayName && m.displayName !== m.id ? ` — ${esc(m.displayName)}` : ''}</option>`)
      .join('');
    if (curVal) selectEl.value = curVal;
  }

  async function fetchGeminiModels(silent = false) {
    const st = $('gemini-models-status');
    const key = $('set-gemini-key').value.trim();
    if (!key && !settings?.gemini?.hasKey) {
      if (!silent) {
        st.style.color = 'var(--rose)';
        st.textContent = '请先填写 Gemini API Key，再点拉取可用模型';
      }
      return;
    }
    st.style.color = 'var(--muted)';
    st.textContent = '正在从你的 Google AI Studio 账号拉取全部可用 Gemini 模型…';
    try {
      const res = await api('/api/models/gemini', {
        method: 'POST',
        body: JSON.stringify({
          apiKey: key,
          proxyUrl: $('set-proxy').value.trim()
        })
      });
      const liveList = res.liveModels || [];
      const coachList = res.coachModels || [];
      if (liveList.length > 0) {
        syncModelSelect($('select-gemini-live'), $('set-gemini-live'), liveList);
      }
      if (coachList.length > 0) {
        syncModelSelect($('select-gemini-coach'), $('set-gemini-coach'), coachList);
      }
      st.style.color = 'var(--green)';
      st.textContent = `已从你的 Key 实时拉取：${liveList.length} 个 Live 实时语音模型、${coachList.length} 个纠音分析模型（点击上方下拉框即可查看全部并切换）`;
      if (!silent) toast('已拉取你账号的全部可用 Gemini 模型');
    } catch (err) {
      st.style.color = 'var(--rose)';
      st.textContent = `拉取失败：${err.message}`;
    }
  }

  function syncKeyInputUI(inputId, wrapId, chkId, hasKey, defaultPlaceholder) {
    const inp = $(inputId);
    const wrap = $(wrapId);
    const chk = $(chkId);
    if (inp) {
      inp.value = '';
      inp.placeholder = hasKey ? '✓ 已保存密钥（留空保持不变，输入新值可替换）' : defaultPlaceholder;
    }
    if (chk) chk.checked = false;
    if (wrap) wrap.hidden = !hasKey;
  }

  // ---------- Settings ----------
  function populateSettings(cfg, detectedProxy) {
    settings = cfg;
    syncOfflineAudioGuard();
    mode = cfg.mode || 'turn';
    document.querySelectorAll('#lang-switch .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.lang === cfg.targetLang));
    document.querySelectorAll('#mode-pills .mode-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
    $('level-select').value = cfg.level || 'intermediate';
    $('feedback-style').value = cfg.feedbackStyle || 'sage';
    $('chk-show-zh').checked = cfg.showTranslation !== false;
    if ($('chk-mentor-memory')) $('chk-mentor-memory').checked = cfg.enableMentorMemory !== false;

    $('set-engine').value = cfg.engine || 'auto';
    if ($('set-offline-strict')) $('set-offline-strict').checked = Boolean(cfg.offlineStrict);
    if ($('set-local-llm')) $('set-local-llm').value = cfg.local?.llmModel || 'mlx-community/Qwen3-4B-4bit';
    if ($('set-local-whisper')) {
      const wVal = cfg.local?.whisperModel || 'hybrid-phase26';
      const wSel = $('set-local-whisper');
      if (wSel.tagName === 'SELECT' && !Array.from(wSel.options).some((o) => o.value === wVal)) {
        const opt = document.createElement('option');
        opt.value = wVal;
        opt.textContent = `${wVal}（自定义）`;
        wSel.appendChild(opt);
      }
      wSel.value = wVal;
    }
    if ($('set-local-url')) $('set-local-url').value = cfg.local?.baseUrl || 'http://127.0.0.1:3891';
    if ($('set-local-voice-en')) $('set-local-voice-en').value = cfg.local?.ttsVoiceEn || 'af_heart';
    syncKeyInputUI('set-gemini-key', 'wrap-clear-gemini-key', 'chk-clear-gemini-key', Boolean(cfg.gemini?.hasKey), 'AIza...');
    $('set-gemini-live').value = cfg.gemini?.liveModel || 'gemini-4-live';
    $('set-gemini-coach').value = cfg.gemini?.coachModel || 'gemini-3.8-flash';
    $('set-gemini-voice').value = cfg.gemini?.voice || 'Aoede';

    syncModelSelect($('select-gemini-live'), $('set-gemini-live'), [
      { id: 'gemini-4-live', displayName: 'Gemini 4 Live（推荐 · 最新低延迟实时语音）' },
      { id: 'gemini-3.8-live', displayName: 'Gemini 3.8 Live' },
      { id: 'gemini-3.1-flash-live-preview', displayName: 'Gemini 3.1 Flash Live Preview' },
      { id: 'gemini-2.5-flash-native-audio-preview-12-2025', displayName: 'Gemini 2.5 Flash Native Audio' }
    ]);
    syncModelSelect($('select-gemini-coach'), $('set-gemini-coach'), [
      { id: 'gemini-4-neon', displayName: 'Gemini 4 Neon' },
      { id: 'gemini-4-carbon', displayName: 'Gemini 4 Carbon' },
      { id: 'gemini-3.8-flash', displayName: 'Gemini 3.8 Flash（高速纠音）' },
      { id: 'gemini-2.5-pro', displayName: 'Gemini 2.5 Pro' },
      { id: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash' }
    ]);

    syncKeyInputUI('set-openai-key', 'wrap-clear-openai-key', 'chk-clear-openai-key', Boolean(cfg.openai?.hasKey), 'sk-...');
    $('set-openai-url').value = cfg.openai?.baseUrl || 'https://api.openai.com/v1';
    $('set-openai-rt').value = cfg.openai?.realtimeModel || 'gpt-4o-realtime-preview';
    $('set-openai-voice').value = cfg.openai?.voice || 'coral';

    syncKeyInputUI('set-deepseek-key', 'wrap-clear-deepseek-key', 'chk-clear-deepseek-key', Boolean(cfg.deepseek?.hasKey), 'sk-...');
    $('set-deepseek-model').value = cfg.deepseek?.model || 'deepseek-chat';
    $('set-deepseek-url').value = cfg.deepseek?.baseUrl || 'https://api.deepseek.com/v1';

    $('set-accent').value = cfg.englishAccent || 'us';
    $('set-rate').value = String(cfg.speechRate || 1);
    $('set-proxy').value = cfg.proxyUrl || '';
    if (detectedProxy !== undefined) {
      $('proxy-info').textContent = detectedProxy
        ? `已自动检测到系统代理：${detectedProxy}`
        : '当前未检测到系统代理（直连模式）';
    }
  }

  function collectSettings() {
    const gemKey = $('set-gemini-key').value.trim();
    const oaiKey = $('set-openai-key').value.trim();
    const dsKey = $('set-deepseek-key').value.trim();
    return {
      ...settings,
      revision: settings?.revision || 1,
      engine: $('set-engine').value,
      offlineStrict: $('set-offline-strict') ? $('set-offline-strict').checked : Boolean(settings?.offlineStrict),
      mode,
      level: $('level-select').value,
      feedbackStyle: $('feedback-style').value,
      enableMentorMemory: $('chk-mentor-memory') ? $('chk-mentor-memory').checked : (settings?.enableMentorMemory !== false),
      showTranslation: $('chk-show-zh').checked,
      englishAccent: $('set-accent').value,
      speechRate: Number($('set-rate').value) || 1.0,
      proxyUrl: $('set-proxy').value.trim(),
      local: {
        baseUrl: $('set-local-url')?.value.trim() || 'http://127.0.0.1:3891',
        llmModel: $('set-local-llm')?.value || 'mlx-community/Qwen3-4B-4bit',
        whisperModel: $('set-local-whisper')?.value.trim() || 'hybrid-phase26',
        ttsVoiceEn: $('set-local-voice-en')?.value || 'af_heart',
        ttsVoiceJa: settings?.local?.ttsVoiceJa || 'jf_alpha',
        autoStart: true
      },
      gemini: {
        apiKey: gemKey,
        clearKey: Boolean(!gemKey && $('chk-clear-gemini-key')?.checked),
        liveModel: $('set-gemini-live').value.trim() || 'gemini-4-live',
        coachModel: $('set-gemini-coach').value.trim() || 'gemini-3.8-flash',
        voice: $('set-gemini-voice').value
      },
      openai: {
        apiKey: oaiKey,
        clearKey: Boolean(!oaiKey && $('chk-clear-openai-key')?.checked),
        baseUrl: $('set-openai-url').value.trim() || 'https://api.openai.com/v1',
        realtimeModel: $('set-openai-rt').value.trim() || 'gpt-4o-realtime-preview',
        coachModel: settings?.openai?.coachModel || 'gpt-4o-mini',
        voice: $('set-openai-voice').value
      },
      deepseek: {
        apiKey: dsKey,
        clearKey: Boolean(!dsKey && $('chk-clear-deepseek-key')?.checked),
        baseUrl: $('set-deepseek-url').value.trim() || 'https://api.deepseek.com/v1',
        model: $('set-deepseek-model').value.trim() || 'deepseek-chat'
      }
    };
  }

  async function savePreferences(patch) {
    try {
      const res = await api('/api/settings/preferences', {
        method: 'PATCH',
        body: JSON.stringify(patch)
      });
      const becameOffline = !isOfflineStrictActive() && Boolean(res.settings?.offlineStrict || res.settings?.engine === 'local');
      settings = res.settings;
      liveReady = Boolean(res.liveReady);
      syncOfflineAudioGuard();
      if ($('set-offline-strict')) $('set-offline-strict').checked = Boolean(settings.offlineStrict);
      if ($('set-engine')) $('set-engine').value = settings.engine || 'auto';
      if (becameOffline) teardownActiveCloudOrBrowserAudio();
      updateModeBanner();
      broadcastSettingsSync(settings, liveReady);
    } catch (err) {
      toast(err.message);
    }
  }

  async function saveSettings(silent = false, explicitConfirmExitOffline = false) {
    const prevOffline = isOfflineStrictActive();
    const payload = collectSettings();
    if (explicitConfirmExitOffline) {
      payload.confirmExitOffline = true;
    }
    try {
      const res = await api('/api/settings', { method: 'POST', body: JSON.stringify(payload) });
      const localModeSnapshot = mode;
      const preserveLocalCallMode = isLiveConnected || isRecordingTurn;
      populateSettings(res.settings);
      if (preserveLocalCallMode) {
        mode = localModeSnapshot;
        settings.mode = localModeSnapshot;
        document.querySelectorAll('#mode-pills .mode-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
      }
      // Switching into OfflineStrict IMMEDIATELY kills active cloud WS & browser STT!
      if (!prevOffline && isOfflineStrictActive()) {
        teardownActiveCloudOrBrowserAudio();
      }
      liveReady = Boolean(res.liveReady);
      updateModeBanner();
      broadcastSettingsSync(settings, liveReady);
      if (!silent) toast('设置已保存');
    } catch (err) {
      if (err.status === 409 && err.payload?.settings) {
        liveReady = Boolean(err.payload.liveReady);
        populateSettings(err.payload.settings);
        teardownActiveCloudOrBrowserAudio();
        updateModeBanner();
        toast(err.payload.error || '🛡 另一个标签页已开启严格纯离线模式，已同步离线保护');
        return;
      }
      throw err;
    }
  }

  // ---------- Sage Session Reflection & Archive ----------
  function renderReflectionHTML(rec, inModal = false) {
    const dateStr = rec.createdAt ? new Date(rec.createdAt).toLocaleString('zh-CN', { hour12: false }) : '';
    const lang = rec.targetLang === 'ja' ? 'ja' : 'en';
    return `
      <div class="ref-card" data-ref-id="${esc(rec.id)}">
        <div class="ref-meta">
          <div>
            <h3 style="font-size:17px;font-weight:800;">🦉 ${esc(rec.title || '智者深度复盘')}</h3>
            <div class="muted">${dateStr ? `${dateStr} · ` : ''}${esc(rec.scenarioTitle || '')} · 对话 ${rec.turnCount || 0} 轮 · ${rec.avgScore > 0 ? `听感均分 ${rec.avgScore} 分` : '本次侧重表达与声学观察'}</div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${rec.id ? `<a class="tiny-btn" href="/api/reflections/export?id=${encodeURIComponent(rec.id)}" download>📄 导出笔记</a>` : ''}
            ${Array.isArray(rec.vocabSuggestions) && rec.vocabSuggestions.length > 0 ? `<button class="tiny-btn btn-ref-save-vocab" data-id="${esc(rec.id)}">★ 一键收词 (${rec.vocabSuggestions.length})</button>` : ''}
            ${!inModal && rec.id ? `<button class="tiny-btn btn-ref-del" data-id="${esc(rec.id)}">🗑</button>` : ''}
          </div>
        </div>

        ${rec.sageLetter ? `<div class="sage-quote">${esc(rec.sageLetter)}</div>` : ''}

        ${rec.nextPracticeGoal ? `<div class="ref-goal">🌱 下次开口微练习：${esc(rec.nextPracticeGoal)}</div>` : ''}

        <div class="ref-grid">
          ${Array.isArray(rec.strengths) && rec.strengths.length > 0 ? `
            <div class="ref-box">
              <strong style="color:var(--green);">✨ 做得出色的地方</strong>
              <ul>${rec.strengths.map((s) => `<li>${esc(s)}</li>`).join('')}</ul>
            </div>` : ''}
          ${Array.isArray(rec.thinkingPatterns) && rec.thinkingPatterns.length > 0 ? `
            <div class="ref-box">
              <strong style="color:var(--cyan);">🧠 中式思维与表达惯性</strong>
              <ul>${rec.thinkingPatterns.map((s) => `<li>${esc(s)}</li>`).join('')}</ul>
            </div>` : ''}
          ${Array.isArray(rec.pronunciationRoots) && rec.pronunciationRoots.length > 0 ? `
            <div class="ref-box">
              <strong style="color:var(--amber);">🎯 发音根源突破点</strong>
              <ul>${rec.pronunciationRoots.map((s) => `<li>${esc(s)}</li>`).join('')}</ul>
            </div>` : ''}
          ${Array.isArray(rec.codeSwitchTop) && rec.codeSwitchTop.length > 0 ? `
            <div class="ref-box">
              <strong style="color:var(--primary);">🔄 高频卡壳中文升级</strong>
              ${rec.codeSwitchTop.map((c) => `
                <div class="cs-arrow">
                  <span class="cs-zh">${esc(c.chinese)}</span><span>→</span><span class="cs-target">${esc(c.target)}</span>
                  <button class="tiny-btn ref-speak" data-text="${esc(c.target)}" data-lang="${lang}">🔊</button>
                </div>
              `).join('')}
            </div>` : ''}
        </div>

        ${Array.isArray(rec.keyUpgrades) && rec.keyUpgrades.length > 0 ? `
          <div style="display:flex;flex-direction:column;gap:8px;">
            <strong style="font-size:13px;color:var(--muted);">💎 本次最值得回味的经典句精修</strong>
            ${rec.keyUpgrades.map((u) => `
              <div class="ref-upgrade-item">
                <div class="muted">原句：${esc(u.original)}</div>
                <div><span class="tier-tag">日常地道</span> <strong>${esc(u.natural)}</strong> <button class="tiny-btn ref-speak" data-text="${esc(u.natural)}" data-lang="${lang}">🔊</button></div>
                ${u.elevated ? `<div><span class="tier-tag elevated">优雅进阶</span> <strong>${esc(u.elevated)}</strong> <button class="tiny-btn ref-speak" data-text="${esc(u.elevated)}" data-lang="${lang}">🔊</button></div>` : ''}
                ${u.why ? `<div class="muted">🦉 ${esc(u.why)}</div>` : ''}
              </div>
            `).join('')}
          </div>` : ''}
      </div>
    `;
  }

  function bindReflectionCardEvents(root, recLookup) {
    root.querySelectorAll('.ref-speak').forEach((b) => {
      b.addEventListener('click', () => {
        speakTTS({ text: b.dataset.text, lang: b.dataset.lang || 'en', accent: settings.englishAccent, rate: settings.speechRate });
      });
    });
    root.querySelectorAll('.btn-ref-save-vocab').forEach((b) => {
      b.addEventListener('click', async () => {
        const rec = recLookup(b.dataset.id);
        if (!rec || !Array.isArray(rec.vocabSuggestions)) return;
        let saved = 0;
        for (const v of rec.vocabSuggestions) {
          try {
            await api('/api/vocab', {
              method: 'POST',
              body: JSON.stringify({
                word: v.word,
                lang: v.lang || (rec.targetLang === 'ja' ? 'ja' : 'en'),
                reading: v.reading || '',
                phonetic: v.phonetic || '',
                translation: v.translation || '',
                pronunciationTip: v.tip || ''
              })
            });
            saved++;
          } catch (_) {}
        }
        b.textContent = `★ 已收藏 ${saved} 条`;
        toast(`已将 ${saved} 条核心表达收入生词本`);
        loadVocab();
      });
    });
    root.querySelectorAll('.btn-ref-del').forEach((b) => {
      b.addEventListener('click', async () => {
        await api(`/api/reflections?id=${encodeURIComponent(b.dataset.id)}`, { method: 'DELETE' });
        toast('已移除该复盘记录');
        loadReflections();
      });
    });
  }

  async function checkLocalEngineStatus(silent = false) {
    const el = $('local-engine-status');
    try {
      const res = await api('/api/local/status');
      const st = res.status || {};
      if (st.running) {
        const mem = st.memoryMb ? `RSS ${st.memoryMb.rssMb}MB / Metal ${st.memoryMb.metalActiveMb}MB` : '';
        if (el) {
          el.style.color = 'var(--green)';
          el.textContent = `🟢 本机离线引擎在线（${st.device || 'Apple Silicon'}）· LLM: ${st.llmModel} · ASR: ${st.asrBackend || st.whisperModel} · TTS: ${st.ttsEngine} · 声学: ${st.acousticEngine} · ${mem}`;
        }
        if (!silent) toast('🟢 本机离线 MLX + Praat 引擎运行正常');
        return true;
      }
      if (el) {
        el.style.color = 'var(--amber)';
        el.textContent = `⚠ 本机离线引擎未运行（127.0.0.1:3891）。运行 ./scripts/start-local-engine.sh 即可开启 0 Token 纯离线语音与 Praat F0 声学测量。`;
      }
      return false;
    } catch (_) {
      return false;
    }
  }

  // ---------- Phase 2: Acoustic & Minimal Pairs Drill Studio (5-Step Ear-Before-Mouth) ----------
  async function loadDrills() {
    if (drillsList.length === 0) {
      try {
        const res = await api('/api/drills');
        drillsList = res.drills || [];
      } catch (_) {}
    }
    renderDrillList();
    if (!selectedDrill && drillsList.length > 0) {
      selectDrill(drillsList[0]);
    }
  }

  function renderDrillList() {
    const activeLang = document.querySelector('#drill-lang-filter .seg-btn.active')?.dataset.lang || 'all';
    const filtered = drillsList.filter((d) => activeLang === 'all' || d.lang === activeLang);
    const listEl = $('drill-list');
    if (!listEl) return;
    listEl.innerHTML = filtered.map((d) => `
      <button class="drill-item-btn ${selectedDrill?.id === d.id ? 'active' : ''}" data-id="${d.id}">
        <div style="font-weight:700;font-size:13.5px;">${d.lang === 'ja' ? '🇯🇵' : '🇬🇧'} ${esc(d.title)}</div>
        <div class="muted">${esc(d.skillKey)}</div>
      </button>
    `).join('');
    listEl.querySelectorAll('.drill-item-btn').forEach((b) => {
      b.addEventListener('click', () => {
        const d = drillsList.find((x) => x.id === b.dataset.id);
        if (d) selectDrill(d);
      });
    });
  }

  function abortActiveDrillRecording() {
    drillRecording = false;
    try { drillMic.stop(); } catch (_) {}
  }

  function resetDrillSpeakingState(drill) {
    drillSpeakingState = {
      status: 'not_attempted',
      evalId: '',
      recordingId: '',
      drillId: drill?.id || '',
      skill: drill?.skillKey || '',
      targetText: '',
      phonemeStatus: '',
      drillCategory: drill?.category || ''
    };
  }

  function selectDrill(drill) {
    drillContextSeq++;
    abortActiveDrillRecording();
    selectedDrill = drill;
    drillQuizAnswer = null;
    drillQuizStats = { total: 0, right: 0 };
    drillQuizId = `quiz_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    resetDrillSpeakingState(drill);
    renderDrillList();
    renderDrillStage(drill, 0);
  }

  function formatDrillSpeakingBadge() {
    const map = {
      not_attempted: { text: '开口状态：尚未录音（不会写入发音弱项）', cls: 'l0' },
      insufficient_evidence: { text: '开口状态：证据不足（不会写入发音弱项）', cls: 'l0' },
      review_suggested: { text: '开口状态：检测到声学差异（可复听并记录）', cls: 'l2' },
      clear: { text: '开口状态：声学走势与时长未见明显异常', cls: 'l3' }
    };
    const item = map[drillSpeakingState.status] || map.not_attempted;
    if (drillSpeakingState.phonemeStatus === 'not_evaluated' && (drillSpeakingState.status === 'clear' || drillSpeakingState.status === 'review_suggested')) {
      return `<span class="evidence-pill l2">音素暂未自动判定（仅保存盲听成绩）</span>`;
    }
    return `<span class="evidence-pill ${item.cls}">${item.text}</span>`;
  }

  function renderDrillStage(drill, activeOptIdx = 0) {
    const stage = $('drill-stage');
    if (!stage || !drill) return;
    const opts = drill.options || [];
    const curOpt = opts[activeOptIdx] || opts[0];

    stage.innerHTML = `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <h3 style="font-size:17px;font-weight:800;">${drill.lang === 'ja' ? '🇯🇵' : '🇬🇧'} ${esc(drill.title)}</h3>
          <span class="evidence-pill l3">L3 本地 Praat F0 / 时长声学实测</span>
        </div>
        <div class="sage-quote">🦉 ${esc(drill.focusTip)}</div>

        <strong style="font-size:13px;color:var(--muted);">第一步：对比听辨（先用耳朵听清差别，点击卡片选中跟读项）</strong>
        <div class="drill-options-grid">
          ${opts.map((o, idx) => `
            <div class="drill-opt-card ${idx === activeOptIdx ? 'selected' : ''}" data-opt="${idx}">
              <div class="drill-opt-word">${esc(o.word)}</div>
              ${o.pitchMark ? `<div class="drill-pitch-mark">${esc(o.pitchMark)}</div>` : ''}
              ${o.ipa ? `<div class="issue-ipa">${esc(o.ipa)}</div>` : ''}
              <div class="muted">${esc(o.meaning)}</div>
              <div class="msg-actions" style="margin-top:4px;">
                <button class="tiny-btn dr-listen" data-idx="${idx}">🔊 听示范</button>
                <button class="tiny-btn dr-slow" data-idx="${idx}">0.75x 慢读</button>
                <button class="tiny-btn dr-pick" data-idx="${idx}">${idx === activeOptIdx ? '✓ 正在练这词' : '选这词练'}</button>
              </div>
            </div>
          `).join('')}
        </div>
      </div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong style="font-size:13.5px;">第二步：盲听测试（先听后说，测测耳朵能否分辨！）</strong>
          <span class="muted" id="dr-quiz-score">听辨成绩：${drillQuizStats.right} / ${drillQuizStats.total}</span>
        </div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <button class="btn btn-primary" id="dr-quiz-play">🎲 随机播放一个（盲听）</button>
          <span class="muted" id="dr-quiz-hint">点击按钮听音，然后在下方选出你听到的词</span>
        </div>
        <div class="quiz-choices" id="dr-quiz-choices">
          ${opts.map((o, idx) => `<button class="quiz-choice-btn" data-idx="${idx}">${esc(o.word)} <small style="font-weight:500;color:var(--muted);">(${esc(o.meaning)})</small></button>`).join('')}
        </div>
      </div>

      <div class="card">
        <strong style="font-size:13.5px;">第三步 & 第四步：自主发音 + 句中迁移（实时对比 F0 半音曲线与时长）</strong>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <label class="mini-check"><input type="radio" name="dr-mode" value="word" checked> 练单词/词+助词：<strong>${esc(curOpt.word)}</strong></label>
          <label class="mini-check"><input type="radio" name="dr-mode" value="sentence"> 练句中迁移：<strong>${esc(curOpt.sentence)}</strong></label>
        </div>
        <div class="muted">${esc(curOpt.sentenceZh || '')}</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <button class="btn" id="dr-speak-ref">🔊 先听当前目标示范</button>
          <button class="btn btn-primary" id="dr-record-btn">🎙 点击开始录音实测</button>
          <button class="btn btn-sage" id="dr-save-profile">✅ 保存本次训练记录</button>
          <span id="dr-speaking-state-pill">${formatDrillSpeakingBadge()}</span>
        </div>
        <div id="dr-acoustic-out"></div>
      </div>
    `;

    const currentTargetText = () => {
      const m = stage.querySelector('input[name="dr-mode"]:checked')?.value || 'word';
      return m === 'sentence' ? curOpt.sentence : curOpt.word;
    };

    stage.querySelectorAll('.dr-listen').forEach((b) => b.addEventListener('click', () => {
      const o = opts[Number(b.dataset.idx)];
      speakTTS({ text: o.word, lang: drill.lang, accent: settings.englishAccent, rate: settings.speechRate });
    }));
    stage.querySelectorAll('.dr-slow').forEach((b) => b.addEventListener('click', () => {
      const o = opts[Number(b.dataset.idx)];
      speakTTS({ text: o.word, lang: drill.lang, accent: settings.englishAccent, rate: settings.speechRate, slow: true });
    }));
    stage.querySelectorAll('.dr-pick').forEach((b) => b.addEventListener('click', () => {
      drillContextSeq++;
      abortActiveDrillRecording();
      resetDrillSpeakingState(drill);
      renderDrillStage(drill, Number(b.dataset.idx));
    }));
    stage.querySelectorAll('input[name="dr-mode"]').forEach((r) => r.addEventListener('change', () => {
      drillContextSeq++;
      abortActiveDrillRecording();
      resetDrillSpeakingState(drill);
      if ($('dr-speaking-state-pill')) $('dr-speaking-state-pill').innerHTML = formatDrillSpeakingBadge();
      if ($('dr-acoustic-out')) $('dr-acoustic-out').innerHTML = '';
    }));

    stage.querySelector('#dr-quiz-play')?.addEventListener('click', () => {
      const idx = Math.floor(Math.random() * opts.length);
      drillQuizAnswer = idx;
      stage.querySelectorAll('.quiz-choice-btn').forEach((x) => x.classList.remove('right', 'wrong'));
      $('dr-quiz-hint').textContent = '🎧 已播放，请选出你刚才听到的词！';
      speakTTS({ text: opts[idx].word, lang: drill.lang, accent: settings.englishAccent, rate: settings.speechRate });
    });

    stage.querySelectorAll('.quiz-choice-btn').forEach((b) => b.addEventListener('click', () => {
      if (drillQuizAnswer === null) {
        toast('请先点「🎲 随机播放一个」开始盲听');
        return;
      }
      const picked = Number(b.dataset.idx);
      drillQuizStats.total++;
      if (picked === drillQuizAnswer) {
        drillQuizStats.right++;
        b.classList.add('right');
        $('dr-quiz-hint').textContent = `✅ 听对了！正是「${opts[picked].word}」`;
      } else {
        b.classList.add('wrong');
        stage.querySelector(`.quiz-choice-btn[data-idx="${drillQuizAnswer}"]`)?.classList.add('right');
        $('dr-quiz-hint').textContent = `💡 刚才播放的是「${opts[drillQuizAnswer].word}」，可以再点一次对比听清差别`;
      }
      $('dr-quiz-score').textContent = `听辨成绩：${drillQuizStats.right} / ${drillQuizStats.total}`;
      drillQuizAnswer = null;
    }));

    stage.querySelector('#dr-speak-ref')?.addEventListener('click', () => {
      speakTTS({ text: currentTargetText(), lang: drill.lang, accent: settings.englishAccent, rate: settings.speechRate });
    });

    stage.querySelector('#dr-record-btn')?.addEventListener('click', async (e) => {
      const btn = e.currentTarget;
      if (!drillRecording) {
        // Phase 2.5.2 P1-1: Starting a new take on the SAME word immediately invalidates any in-flight earlier analysis!
        const myRecSeq = ++drillContextSeq;
        resetDrillSpeakingState(drill);
        if ($('dr-speaking-state-pill')) $('dr-speaking-state-pill').innerHTML = formatDrillSpeakingBadge();
        stopTTS();
        try {
          const started = await drillMic.start({ targetSampleRate: 16000 });
          if (started === false || myRecSeq !== drillContextSeq) {
            if (myRecSeq === drillContextSeq) drillMic.stop();
            return;
          }
          drillRecording = true;
          btn.textContent = '⏹ 结束录音并绘制 F0 曲线';
        } catch (err) {
          toast(`麦克风打开失败：${err.message}`);
        }
        return;
      }
      drillRecording = false;
      btn.textContent = '🎙 重新录音实测';
      const wav = drillMic.stop();
      if (!wav || wav.durationSec < 0.2) return toast('录音时间太短');
      const selfUrl = URL.createObjectURL(wav.blob);
      const refText = currentTargetText();
      const mySeq = drillContextSeq;
      const myDrillId = drill.id;
      const mySkill = drill.skillKey;
      const myLang = drill.lang;
      const recId = `rec_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      const out = $('dr-acoustic-out');
      out.innerHTML = `<div class="muted">📈 正在用本机 Praat 提取你的原声与母语示范的双轨半音 F0 曲线…</div>`;
      try {
        const res = await api('/api/acoustic/analyze', {
          method: 'POST',
          body: JSON.stringify({
            userAudioBase64: wav.base64,
            refText,
            targetText: refText,
            lang: myLang,
            accent: settings.englishAccent,
            drillId: myDrillId,
            skill: mySkill,
            recordingId: recId,
            drillCategory: drill.category || ''
          })
        });
        // Phase 2.5.1 Race Guard: if user switched drill/word/mode while Praat was running, discard stale response!
        if (mySeq !== drillContextSeq || selectedDrill?.id !== myDrillId || currentTargetText() !== refText) {
          return;
        }
        const rep = res.report;
        const st = (!rep.quality?.ok || rep.verdict === 'insufficient_evidence')
          ? 'insufficient_evidence'
          : (rep.verdict === 'clear' ? 'clear' : 'review_suggested');
        drillSpeakingState = {
          status: st,
          evalId: rep.evaluationId || '',
          recordingId: recId,
          drillId: myDrillId,
          skill: mySkill,
          targetText: refText,
          phonemeStatus: rep.phonemeStatus || '',
          drillCategory: drill.category || ''
        };
        if ($('dr-speaking-state-pill')) $('dr-speaking-state-pill').innerHTML = formatDrillSpeakingBadge();
        out.innerHTML = `
          ${renderAcousticBlockHTML(rep, 'dr-f0-canvas')}
          <div class="msg-actions" style="margin-top:8px;">
            <button class="tiny-btn" id="dr-ab-compare" style="border-color:var(--cyan);color:var(--cyan);">🔁 原声 vs 示范连播</button>
            <button class="tiny-btn" id="dr-play-self">▶ 听自己原声</button>
          </div>
        `;
        requestAnimationFrame(() => drawF0Canvas($('dr-f0-canvas'), rep));
        $('dr-play-self')?.addEventListener('click', () => new Audio(selfUrl).play().catch(() => {}));
        $('dr-ab-compare')?.addEventListener('click', () => {
          compareSelfAndTTS({ selfAudioUrl: selfUrl, text: refText, lang: myLang, accent: settings.englishAccent, rate: settings.speechRate });
        });
      } catch (err) {
        if (mySeq !== drillContextSeq || selectedDrill?.id !== myDrillId) return;
        resetDrillSpeakingState(drill);
        drillSpeakingState.status = 'insufficient_evidence';
        if ($('dr-speaking-state-pill')) $('dr-speaking-state-pill').innerHTML = formatDrillSpeakingBadge();
        out.innerHTML = `<div style="color:var(--amber);font-size:12.5px;">⚠ 声学分析暂不可用：${esc(err.message)}（请确认本地引擎 127.0.0.1:3891 已启动）</div>
          <div class="msg-actions" style="margin-top:6px;"><button class="tiny-btn" id="dr-play-self">▶ 仍可回放自己的原声</button></div>`;
        $('dr-play-self')?.addEventListener('click', () => new Audio(selfUrl).play().catch(() => {}));
      }
    });

    stage.querySelector('#dr-save-profile')?.addEventListener('click', async () => {
      const targetTxt = currentTargetText();
      const res = await api('/api/profile/drill', {
        method: 'POST',
        body: JSON.stringify({
          drillId: drill.id,
          recordingId: drillSpeakingState.recordingId || '',
          lang: drill.lang,
          skill: drill.skillKey,
          example: targetTxt,
          quizId: drillQuizId,
          listeningTotal: drillQuizStats.total,
          listeningRight: drillQuizStats.right,
          evaluationId: drillSpeakingState.evalId,
          speakingStatus: drillSpeakingState.status
        })
      });
      const notes = [];
      if (res.recordedListening) notes.push(`盲听成绩 (${drillQuizStats.right}/${drillQuizStats.total}) 已独立记录`);
      if (res.recordedSpeaking) notes.push('L3 实测结果已写入发音档案');
      else if (res.speakingReason) notes.push(res.speakingReason);
      toast(notes.length > 0 ? notes.join('；') : '当前暂无新的有效练习记录可保存');
    });
  }

  async function loadStructuredProfile() {
    try {
      const res = await api('/api/profile');
      const p = res.profile || {};
      const csEl = $('profile-cs-list');
      const prEl = $('profile-pr-list');
      const stageNames = {
        new: '待主动重述',
        reformulated: '已提示重述·待间隔复现',
        short_term_recalled: '短期自主复现·待跨日巩固',
        cross_session_recalled: '跨会话复现·待长期掌握',
        recalled: '已自主复现',
        mastered: '✅ 长期掌握'
      };
      if (csEl) {
        const list = p.codeSwitchTargets || [];
        csEl.innerHTML = list.length === 0
          ? '<div class="muted">对话中夹杂中文卡壳后，这里会自动追踪「初次接触 → 提示重述 → 短期复现 → 跨会话复现 → 长期掌握」全过程。</div>'
          : list.slice(0, 12).map((c) => `
              <div class="profile-row">
                <div>
                  <span class="cs-zh">${esc(c.chineseCue)}</span> → <strong>${esc(c.target)}</strong>
                  <div class="muted">${c.lang === 'ja' ? '🇯🇵' : '🇬🇧'} ${stageNames[c.stage] || c.stage} · 跨会话自主说出 ${c.autonomousUses || 0} 次</div>
                </div>
                <button class="tiny-btn pr-del" data-kind="codeswitch" data-id="${esc(c.id)}">✕</button>
              </div>
            `).join('');
      }
      if (prEl) {
        const list = p.pronunciationSkills || [];
        const ds = p.drillStats || {};
        const listenHtml = ds.listeningTotal > 0
          ? `<div class="muted" style="margin-bottom:8px;">👂 独立盲听统计：累计答对 ${ds.listeningRight || 0} / ${ds.listeningTotal} 题（与开口声学证据完全隔离）</div>`
          : '';
        prEl.innerHTML = listenHtml + (list.length === 0
          ? '<div class="muted">仅录入经后端核验的 L2+ 真实听音与 L3 声学实测证据（未录音、证据不足、未支持的音素绝不写入假弱项）。</div>'
          : list.slice(0, 12).map((sk) => `
              <div class="profile-row" style="${sk.suspectLegacy ? 'border:1px solid rgba(245,158,11,0.45);background:rgba(245,158,11,0.08);' : ''}">
                <div>
                  <strong>${sk.lang === 'ja' ? '🇯🇵' : '🇬🇧'} ${esc(sk.skill)}</strong>
                  <span class="evidence-pill ${sk.evidenceLevel === 'L3' || sk.evidenceLevel === 'L4' ? 'l3' : 'l2'}">${esc(sk.evidenceLevel)}</span>
                  ${sk.suspectLegacy ? `<span class="evidence-pill l0">⚠ 待审核历史记录（暂不注入记忆）</span>` : ''}
                  <div class="muted">出现 ${sk.opportunities} 次 · 疑似偏差 ${sk.suspectedErrors} 次 · 跨日证实 ${sk.confirmedSessions} 次${sk.suspectReason ? ` · ${esc(sk.suspectReason)}` : ''}</div>
                  ${sk.suspectLegacy ? `
                    <div class="msg-actions" style="margin-top:4px;">
                      <button class="tiny-btn pr-review" data-id="${esc(sk.id)}" data-action="confirm" style="border-color:var(--green);color:var(--green);">✓ 确认为真实弱项</button>
                      <button class="tiny-btn pr-review" data-id="${esc(sk.id)}" data-action="delete" style="border-color:var(--rose);color:var(--rose);">🗑 删除误记</button>
                    </div>` : ''}
                </div>
                <button class="tiny-btn pr-del" data-kind="pronunciation" data-id="${esc(sk.id)}">✕</button>
              </div>
            `).join(''));
      }
      document.querySelectorAll('#structured-profile-grid .pr-review').forEach((b) => {
        b.addEventListener('click', async () => {
          await api('/api/profile/review', {
            method: 'POST',
            body: JSON.stringify({ id: b.dataset.id, action: b.dataset.action })
          });
          toast(b.dataset.action === 'confirm' ? '已确认为真实历史弱项' : '已清除该条历史未核验记录');
          loadReflections();
        });
      });
      document.querySelectorAll('#structured-profile-grid .pr-del').forEach((b) => {
        b.addEventListener('click', async () => {
          await api(`/api/profile?kind=${encodeURIComponent(b.dataset.kind)}&id=${encodeURIComponent(b.dataset.id)}`, { method: 'DELETE' });
          loadReflections();
        });
      });
    } catch (_) {}
  }

  async function loadReflections() {
    loadStructuredProfile();
    try {
      const res = await api('/api/reflections');
      reflectionList = res.reflections || [];
      $('archive-badge').textContent = String(reflectionList.length);
      const memActive = res.memoryActive !== false;
      if ($('chk-mentor-memory')) $('chk-mentor-memory').checked = memActive;
      const tag = $('memory-status-tag');
      if (tag) {
        tag.textContent = memActive ? '长期记忆已开启' : '长期记忆已暂停';
        tag.classList.toggle('audio', memActive);
      }
      const memBox = $('mentor-memory-content');
      if (memBox) {
        if (res.memorySummary) {
          const lines = res.memorySummary.split('\n').slice(1).filter(Boolean);
          memBox.innerHTML = lines.map((l) => `<div style="margin-top:4px;color:var(--text-2);">${esc(l)}</div>`).join('');
        } else {
          memBox.textContent = '完成一次对话并点击顶部「🦉 智者复盘」后，导师会自动记住你的核心薄弱点并在下次对谈中因材施教。';
        }
      }
      const listEl = $('archive-list');
      if (!listEl) return;
      if (reflectionList.length === 0) {
        listEl.innerHTML = `<div class="card" style="text-align:center;">还没有保存的修行复盘。对谈结束后点顶部「🦉 智者复盘」，智者会为你写下一份长期可回看的深度剖析。</div>`;
        return;
      }
      listEl.innerHTML = reflectionList.map((r) => renderReflectionHTML(r, false)).join('');
      bindReflectionCardEvents(listEl, (id) => reflectionList.find((x) => x.id === id));
    } catch (_) {}
  }

  async function generateSessionReflection() {
    const userTurns = history.filter((m) => m.role === 'user' && !m._placeholder);
    if (userTurns.length === 0) {
      toast('请先至少说 1 句话，再让智者为你做整场深度复盘');
      return;
    }
    const modal = $('reflection-modal');
    const body = $('reflection-modal-body');
    modal.hidden = false;
    body.innerHTML = `<div class="card" style="text-align:center;padding:30px 20px;">
      <div style="font-size:30px;margin-bottom:8px;">🦉</div>
      <div style="font-weight:700;font-size:15px;">智者正在细读你本轮的 ${userTurns.length} 句表达与语音记录…</div>
      <div class="muted" style="margin-top:6px;">正在提炼中式思维惯性、发音根源突破点与下次微练习心法</div>
    </div>`;

    try {
      const turns = history
        .filter((m) => !m._placeholder)
        .map((m) => ({
          role: m.role,
          text: m.text,
          score: m.coachData?.pronunciationScore || 0,
          evidenceLevel: m.coachData?.evidenceLevel || (m.coachData?.audioAnalyzed ? 'L2' : 'L0'),
          issues: m.coachData?.pronunciationIssues || [],
          codeSwitchFixes: m.coachData?.codeSwitchFixes || [],
          naturalRewrite: m.coachData?.naturalRewrite || ''
        }));
      const res = await api('/api/coach/reflect', {
        method: 'POST',
        body: JSON.stringify({
          targetLang: settings.targetLang,
          level: settings.level,
          scenarioId: settings.scenarioId,
          turns
        })
      });
      const rec = res.reflection;
      body.innerHTML = renderReflectionHTML(rec, true);
      bindReflectionCardEvents(body, () => rec);
      loadReflections();
      toast('🦉 智者复盘已生成并自动存入「修行档案」');
    } catch (err) {
      body.innerHTML = `<div class="card" style="color:var(--rose);">生成复盘失败：${esc(err.message)}</div>`;
    }
  }

  // ---------- Init ----------
  async function init() {
    const [cfgRes, scRes] = await Promise.all([api('/api/settings'), api('/api/scenarios')]);
    scenarios = scRes.scenarios || [];
    liveReady = Boolean(cfgRes.liveReady);
    populateSettings(cfgRes.settings, cfgRes.detectedProxy);
    renderScenarios();
    updateModeBanner();
    resetConversation();
    loadVocab();
    loadReflections();

    document.querySelectorAll('#main-nav .nav-item').forEach((b) => {
      b.addEventListener('click', () => switchView(b.dataset.view));
    });

    document.querySelectorAll('#lang-switch .seg-btn').forEach((b) => {
      b.addEventListener('click', () => {
        settings.targetLang = b.dataset.lang;
        document.querySelectorAll('#lang-switch .seg-btn').forEach((x) => x.classList.toggle('active', x === b));
        resetConversation();
        savePreferences({ targetLang: b.dataset.lang });
      });
    });

    document.querySelectorAll('#mode-pills .mode-btn').forEach((b) => {
      b.addEventListener('click', () => {
        stopLiveSession();
        mode = b.dataset.mode;
        document.querySelectorAll('#mode-pills .mode-btn').forEach((x) => x.classList.toggle('active', x === b));
        updateModeBanner();
        savePreferences({ mode });
      });
    });

    $('btn-toggle-offline')?.addEventListener('click', async (e) => {
      e.currentTarget.blur();
      teardownActiveCloudOrBrowserAudio();
      const nextOffline = !isOfflineStrictActive();
      try {
        const res = await api('/api/settings/offline', {
          method: 'POST',
          body: JSON.stringify({ offlineStrict: nextOffline, confirmExitOffline: !nextOffline })
        });
        settings = res.settings;
        liveReady = Boolean(res.liveReady);
        if ($('set-offline-strict')) $('set-offline-strict').checked = Boolean(settings.offlineStrict);
        if ($('set-engine')) $('set-engine').value = settings.engine;
        syncOfflineAudioGuard();
        updateModeBanner();
        broadcastSettingsSync(settings, liveReady);
        if (nextOffline) {
          const ok = await checkLocalEngineStatus(true);
          toast(ok ? '🛡 已切入严格纯离线模式（所有标签页已同步离线保护并断开云端连接）' : '🛡 已开启严格纯离线模式（请先运行 ./scripts/start-local-engine.sh 启动本地引擎）');
        } else {
          toast('☁️ 已显式退出纯离线，切换回云端模式');
        }
      } catch (err) {
        toast(err.message);
      }
    });
    $('btn-check-local')?.addEventListener('click', () => checkLocalEngineStatus(false));
    document.querySelectorAll('#drill-lang-filter .seg-btn').forEach((b) => {
      b.addEventListener('click', () => {
        document.querySelectorAll('#drill-lang-filter .seg-btn').forEach((x) => x.classList.toggle('active', x === b));
        renderDrillList();
      });
    });

    $('level-select').addEventListener('change', () => savePreferences({ level: $('level-select').value }));
    $('feedback-style').addEventListener('change', () => savePreferences({ feedbackStyle: $('feedback-style').value }));
    $('chk-show-zh').addEventListener('change', (e) => {
      e.target.blur();
      renderMessages();
      savePreferences({ showTranslation: $('chk-show-zh').checked });
    });
    $('btn-reflect-session')?.addEventListener('click', (e) => { e.currentTarget.blur(); generateSessionReflection(); });
    $('btn-close-reflection')?.addEventListener('click', () => { $('reflection-modal').hidden = true; });
    $('reflection-modal')?.addEventListener('click', (e) => { if (e.target === $('reflection-modal')) $('reflection-modal').hidden = true; });
    $('chk-mentor-memory')?.addEventListener('change', async (e) => {
      e.target.blur();
      await savePreferences({ enableMentorMemory: e.target.checked });
      loadReflections();
      toast(e.target.checked ? '🧠 已启用导师长期记忆' : '已暂停导师长期记忆');
    });
    document.addEventListener('click', (e) => {
      const pop = $('word-popover');
      if (pop && !pop.hidden && !pop.contains(e.target) && !e.target.closest('.word-token')) {
        closeWordPopover();
      }
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeWordPopover();
        if ($('reflection-modal') && !$('reflection-modal').hidden) $('reflection-modal').hidden = true;
      }
    });
    $('btn-reset-chat').addEventListener('click', (e) => { e.currentTarget.blur(); resetConversation(); });

    $('btn-voice-main').addEventListener('click', (e) => {
      e.currentTarget.blur();
      if (mode === 'live') toggleLiveSession();
      else toggleTurnRecording();
    });

    // Noise gate threshold slider & Live push-to-talk (persisted in localStorage)
    const gateSlider = $('noise-gate-slider');
    const savedGate = Number(localStorage.getItem('echotalk_noise_gate'));
    if (gateSlider && savedGate >= 6 && savedGate <= 80) {
      gateSlider.value = String(savedGate);
    }
    const syncGate = () => {
      const v = Number(gateSlider.value) || 22;
      noiseGateThreshold = v / 1000;
      $('mic-meter-thresh').style.left = `${Math.min(98, v)}%`;
      try { localStorage.setItem('echotalk_noise_gate', String(v)); } catch (_) {}
    };
    gateSlider?.addEventListener('input', syncGate);
    gateSlider?.addEventListener('change', (e) => e.target.blur());
    syncGate();

    const pttChk = $('chk-live-ptt');
    if (pttChk && localStorage.getItem('echotalk_live_ptt') === '1') {
      pttChk.checked = true;
    }
    pttChk?.addEventListener('change', (e) => {
      // CRITICAL: blur checkbox immediately so pressing Spacebar triggers Push-to-Talk instead of unchecking this box!
      e.target.blur();
      try { localStorage.setItem('echotalk_live_ptt', pttChk.checked ? '1' : '0'); } catch (_) {}
      if (!pttChk.checked) setLivePttHeld(false);
      syncLivePttUI();
      updateMicMeter(0, false);
      toast(pttChk.checked ? '已开启 Live 按住空格（或按住按钮）说话，彻底防周围串音' : '已切换为自动近场降噪收音');
    });

    // Mouse / Touch hold-to-talk button for Live PTT mode
    const pttBtn = $('btn-live-ptt-hold');
    if (pttBtn) {
      const startHold = (e) => {
        if (mode !== 'live' || !isLiveConnected) return;
        e.preventDefault();
        pttBtn.blur();
        setLivePttHeld(true);
      };
      const endHold = (e) => {
        if (!livePttHeld) return;
        e.preventDefault();
        setLivePttHeld(false);
      };
      pttBtn.addEventListener('pointerdown', startHold);
      pttBtn.addEventListener('pointerup', endHold);
      pttBtn.addEventListener('pointerleave', endHold);
      pttBtn.addEventListener('pointercancel', endHold);
    }

    // Press Spacebar to talk (works in BOTH Turn mode AND Live Push-to-Talk mode, never hijacked by checkbox/slider/button focus!)
    let spaceHeld = false;
    document.addEventListener('keydown', (e) => {
      if (e.code !== 'Space') return;
      if (isTypingInTextControl(document.activeElement)) return;
      if (!$('shadow-modal').hidden) return;
      if ($('reflection-modal') && !$('reflection-modal').hidden) return;

      if (mode === 'live' && isLiveConnected && $('chk-live-ptt')?.checked) {
        e.preventDefault();
        if (!e.repeat) setLivePttHeld(true);
        return;
      }
      if (mode !== 'turn') return;
      e.preventDefault();
      if (!e.repeat && !isRecordingTurn) {
        spaceHeld = true;
        toggleTurnRecording();
      }
    });
    document.addEventListener('keyup', (e) => {
      if (e.code !== 'Space') return;
      if (livePttHeld) {
        e.preventDefault();
        setLivePttHeld(false);
        return;
      }
      if (spaceHeld && isRecordingTurn) {
        e.preventDefault();
        spaceHeld = false;
        finishTurnRecording();
      }
    });
    window.addEventListener('blur', () => {
      if (livePttHeld) setLivePttHeld(false);
    });

    const sendTyped = () => {
      const txt = $('text-input').value.trim();
      if (!txt) return;
      $('text-input').value = '';
      if (mode === 'live' && isLiveConnected && liveWS?.readyState === WebSocket.OPEN) {
        liveUserBubbleEl = null;
        liveUserTextAcc = '';
        liveAiBubbleEl = null;
        liveAiTextAcc = '';
        liveTurnHasAiReply = false;
        liveTurnUserFinalized = true;
        history.push({ id: `u_${Date.now()}`, role: 'user', text: txt });
        renderMessages(true);
        liveWS.send(JSON.stringify({ type: 'text', text: txt }));
      } else {
        submitCoachTurn({ transcript: txt });
      }
    };
    $('btn-send-text').addEventListener('click', sendTyped);
    $('text-input').addEventListener('keydown', (e) => { if (e.key === 'Enter') sendTyped(); });

    // Starter sample buttons inside empty coach card
    document.querySelectorAll('.sample-btn').forEach((b) => {
      b.addEventListener('click', () => {
        settings.targetLang = b.dataset.lang;
        document.querySelectorAll('#lang-switch .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.lang === b.dataset.lang));
        submitCoachTurn({ transcript: b.dataset.text });
      });
    });

    // Shadow modal bindings
    $('btn-close-shadow').addEventListener('click', closeShadowModal);
    $('shadow-modal').addEventListener('click', (e) => { if (e.target === $('shadow-modal')) closeShadowModal(); });
    $('btn-shadow-listen').addEventListener('click', () => speakTTS({ text: shadowTarget.text, lang: shadowTarget.lang, accent: settings.englishAccent, rate: settings.speechRate }));
    $('btn-shadow-slow').addEventListener('click', () => speakTTS({ text: shadowTarget.text, lang: shadowTarget.lang, accent: settings.englishAccent, rate: settings.speechRate, slow: true }));
    $('btn-shadow-record').addEventListener('click', toggleShadowRecord);

    // Vocab filters
    $('vocab-search').addEventListener('input', renderVocab);
    $('vocab-lang-filter').addEventListener('change', renderVocab);
    $('vocab-status-filter').addEventListener('change', renderVocab);

    // Settings (explicit user click on Save Settings passes confirmExitOffline when user intentionally unchecked offlineStrict on current revision)
    $('btn-save-settings').addEventListener('click', () => {
      const explicitExit = Boolean(settings?.offlineStrict) && Boolean($('set-offline-strict') && !$('set-offline-strict').checked);
      saveSettings(false, explicitExit).catch((err) => toast(err.message));
    });
    $('select-gemini-live').addEventListener('change', (e) => {
      $('set-gemini-live').value = e.target.value;
    });
    $('select-gemini-coach').addEventListener('change', (e) => {
      $('set-gemini-coach').value = e.target.value;
    });
    $('btn-fetch-gemini-models')?.addEventListener('click', () => fetchGeminiModels(false));
    $('btn-test-engine').addEventListener('click', async () => {
      const out = $('test-engine-out');
      out.textContent = '正在测试引擎连接与中英混说理解…';
      try {
        const res = await api('/api/test-engine', { method: 'POST', body: JSON.stringify({ settings: collectSettings() }) });
        out.style.color = 'var(--green)';
        out.textContent = `连接成功 (${res.latencyMs}ms · ${res.engineUsed}) → ${res.rewrite}`;
      } catch (err) {
        out.style.color = 'var(--rose)';
        out.textContent = `测试失败：${err.message}`;
      }
    });
  }

  init().catch((err) => toast(err.message));
})();
