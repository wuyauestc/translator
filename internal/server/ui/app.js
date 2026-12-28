(function () {
  const $ = (id) => document.getElementById(id);
  const { MicCapture, PCMPlayer, encodeWAV, boostPCM, makeQuietTailBase64, arrayBufferToBase64, speakTTS, compareSelfAndTTS, stopTTS } = window.EchoAudio;

  let settings = null;
  let liveReady = false;
  let scenarios = [];
  let history = []; // { id, role, text, reading, romaji, zh, rubySegments, audioUrl, coachData, lang }
  let vocabList = [];
  let reflectionList = [];
  const wordLookupCache = new Map();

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
  let liveVoiceChunks = [];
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
      livePlayer.interrupt();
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
    if (!data.ok) throw new Error(data.error || `HTTP ${res.status}`);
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
    if (name === 'vocab') loadVocab();
    if (name === 'archive') loadReflections();
    if (name === 'settings' && settings?.gemini?.apiKey && !switchView._fetchedGemini) {
      switchView._fetchedGemini = true;
      fetchGeminiModels(true);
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
        saveSettings(true);
      });
    });
  }

  function updateModeBanner() {
    const banner = $('mode-hint-banner');
    banner.classList.toggle('live-active', isLiveConnected);
    if (mode === 'live') {
      if (isLiveConnected) {
        banner.innerHTML = `<span>🟢 实时全双工语音已接通！直接开口说话，随时可以打断 AI，每句结束后右侧自动生成波形级纠音卡</span><button class="tiny-btn" id="btn-end-live-top">结束通话</button>`;
        $('btn-end-live-top')?.addEventListener('click', stopLiveSession);
      } else if (!liveReady) {
        banner.innerHTML = `<span>⚡ 实时全双工语音（Live）需要 Gemini API Key 或 OpenAI API Key。</span><button class="tiny-btn" id="btn-go-key">去设置填写 Key →</button>`;
        $('btn-go-key')?.addEventListener('click', () => switchView('settings'));
      } else {
        banner.innerHTML = `<span>⚡ 已就绪：点击下方麦克风圆球即可开启 Gemini Live / OpenAI Realtime 低延迟全双工实时口语通话</span>`;
      }
      $('orb-title').textContent = isLiveConnected ? '实时通话中（点击结束）' : '点击开始实时语音通话';
      $('orb-sub').textContent = isLiveConnected ? '支持随时插话打断 · 夹杂中文也能听懂' : '端到端低延迟实时对话 + 异步波形纠音';
      syncLivePttUI();
    } else {
      const holdBtn = $('btn-live-ptt-hold');
      if (holdBtn) holdBtn.hidden = true;
      const hasAudioKey = Boolean(settings?.gemini?.apiKey || settings?.openai?.apiKey);
      banner.innerHTML = hasAudioKey
        ? `<span>🎧 波形精听模式已就绪：直接录音将发送真实音频给多模态 AI 听音纠音（支持中英日混说）</span>`
        : `<span>🆓 当前为免费体验模式（免 Key 可直接试聊与混说翻译）；填入 Gemini Key 可升级为「真·听音逐词纠音 + 实时通话」</span><button class="tiny-btn" id="btn-go-key">升级 Key →</button>`;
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
        return `
          <div class="msg user">
            <div class="bubble">${renderBubbleText(m, idx)}</div>
            <div class="msg-actions">
              ${m.audioUrl ? `<button class="tiny-btn btn-play-self" data-idx="${idx}">▶ 回放原声</button>` : ''}
              ${sc ? `<button class="score-chip ${scoreClass(sc)} btn-inspect-coach" data-idx="${idx}">发音 ${sc} 分 · 智者剖析</button>` : ''}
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

  // ---------- Sidecar Wise Mentor Deep Analysis Card ----------
  function renderCoachCard(data, selfAudioUrl) {
    const panel = $('coach-panel');
    const lang = data.detectedTargetLang || (settings.targetLang === 'ja' ? 'ja' : 'en');
    const s = data.pronunciationScore || 80;
    const acc = data.accuracyScore || s;
    const flu = data.fluencyScore || s;
    const into = data.intonationScore || s;

    const sageTopHtml = (data.sageInsight || data.topPriorityFix)
      ? `<div class="coach-card sage-card">
          <h4><span>🦉 智者点拨 · 直击要害</span></h4>
          ${data.topPriorityFix ? `<div class="priority-pill">🎯 首要突破口：${esc(data.topPriorityFix)}</div>` : ''}
          ${data.sageInsight ? `<div class="sage-quote">${esc(data.sageInsight)}</div>` : ''}
        </div>`
      : '';

    const csHtml = Array.isArray(data.codeSwitchFixes) && data.codeSwitchFixes.length > 0
      ? `<div class="coach-card">
          <h4>🔄 混说中文 → 地道表达</h4>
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
          <h4>🎯 逐词发音诊断（点击听正确示范）</h4>
          ${data.pronunciationIssues.map((it) => `
            <div class="issue-item">
              <div class="issue-head">
                <div>
                  <span class="issue-word">${esc(it.word)}</span>
                  ${it.standard ? `<span class="issue-ipa"> ${esc(it.standard)}</span>` : ''}
                </div>
                <div style="display:flex;gap:4px;">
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

    panel.innerHTML = `
      ${sageTopHtml}

      <div class="coach-card">
        <h4>
          <span>🎧 语音表现诊断</span>
          <span class="badge-tag ${data.audioAnalyzed ? 'audio' : ''}">${data.audioAnalyzed ? '🎧 真实音频听音分析' : '📝 文本/转写分析'}</span>
        </h4>
        <div class="score-row">
          <div class="score-circle ${scoreClass(s)}">${s}<small>总分</small></div>
          <div class="bars">
            <div class="bar-item"><span>准确度</span><div class="bar-track"><div class="bar-fill" style="width:${acc}%"></div></div><strong>${acc}</strong></div>
            <div class="bar-item"><span>流利度</span><div class="bar-track"><div class="bar-fill" style="width:${flu}%"></div></div><strong>${flu}</strong></div>
            <div class="bar-item"><span>语调</span><div class="bar-track"><div class="bar-fill" style="width:${into}%"></div></div><strong>${into}</strong></div>
          </div>
        </div>
        <div style="font-size:13px;color:var(--text-2);">${esc(data.pronunciationSummary || '')}</div>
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
      await mic.start({
        targetSampleRate: 16000,
        onRMS: (rms) => {
          animateOrb(rms);
          updateMicMeter(rms, rms >= noiseGateThreshold);
        }
      });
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
    const provider = settings.engine === 'openai' ? 'openai' : (settings.engine === 'gemini' ? 'gemini' : 'auto');
    const qs = new URLSearchParams({
      provider,
      lang: settings.targetLang,
      level: settings.level,
      feedbackStyle: settings.feedbackStyle,
      scenario: settings.scenarioId
    });

    $('orb-title').textContent = '正在建立实时语音连接…';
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
      const msg = JSON.parse(ev.data);
      if (msg.type === 'ready') {
        isLiveConnected = true;
        $('btn-voice-main').classList.add('live-on');
        $('orb-icon').textContent = '📞';
        updateModeBanner();
        toast(`已接通 ${msg.provider === 'gemini' ? 'Gemini Live' : 'OpenAI Realtime'}（${msg.model || ''}）实时语音！`);

        try {
          await mic.start({
            targetSampleRate: msg.inputSampleRate || 16000,
            onPCM: (int16, _b64, rms) => {
              const pttRequired = Boolean($('chk-live-ptt')?.checked);
              const effThresh = liveAiSpeaking ? Math.min(0.095, noiseGateThreshold * 1.45) : noiseGateThreshold;

              // Gently boost close-range voice (since autoGainControl is off to reject distant people)
              const boosted = boostPCM(int16, 2.2);
              const boostedB64 = arrayBufferToBase64(boosted.buffer);

              // Maintain 3-frame (~240ms) pre-roll ring buffer so initial consonants are never clipped
              livePreRoll.push({ int16: boosted, b64: boostedB64 });
              if (livePreRoll.length > 3) livePreRoll.shift();

              let gateOpen = false;
              if (pttRequired) {
                gateOpen = livePttHeld;
              } else if (rms >= effThresh) {
                gateOpen = true;
                liveGateHoldFrames = 8; // ~640ms smooth tail between words
              } else if (liveGateHoldFrames > 0) {
                gateOpen = true;
                liveGateHoldFrames--;
              }

              updateMicMeter(rms, gateOpen);
              animateOrb(gateOpen ? rms : 0);

              if (ws.readyState === WebSocket.OPEN) {
                if (gateOpen) {
                  // Fresh speech turn onset: cleanly roll over previous turn pointers
                  if (!liveSpeechActive) {
                    if (liveTurnHasAiReply || liveTurnUserFinalized) {
                      liveUserBubbleEl = null;
                      liveUserTextAcc = '';
                      liveAiBubbleEl = null;
                      liveAiTextAcc = '';
                      liveTurnHasAiReply = false;
                      liveTurnUserFinalized = false;
                    }
                    if (livePreRoll.length > 1) {
                      for (let i = 0; i < livePreRoll.length - 1; i++) {
                        ws.send(JSON.stringify({ type: 'audio', data: livePreRoll[i].b64 }));
                        liveVoiceChunks.push(livePreRoll[i].int16);
                      }
                    }
                  }
                  ws.send(JSON.stringify({ type: 'audio', data: boostedB64 }));
                  liveSentSpeechInTurn = true;
                  liveTailSentFrames = 0;
                } else if (liveSentSpeechInTurn) {
                  // Send a brief natural silence tail (160ms for PTT, 320ms for hands-free), then explicitly signal end_turn (audioStreamEnd)!
                  const tailTarget = pttRequired ? 2 : 4;
                  if (liveTailSentFrames < tailTarget) {
                    ws.send(JSON.stringify({ type: 'audio', data: makeQuietTailBase64(int16.length) }));
                    liveTailSentFrames++;
                  } else {
                    ws.send(JSON.stringify({ type: 'end_turn' }));
                    liveSentSpeechInTurn = false;
                    liveTailSentFrames = 0;
                  }
                }
              }

              // Track B local VAD + immediate user turn bubble guarantee
              if (gateOpen) {
                liveSpeechActive = true;
                liveSpeechFrames++;
                liveSilenceFrames = 0;
                liveVoiceChunks.push(boosted);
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
                if (liveSilenceFrames >= finalizeFrames) {
                  const activeFrames = liveSpeechFrames;
                  const chunks = liveVoiceChunks;
                  liveVoiceChunks = [];
                  liveSpeechActive = false;
                  liveSpeechFrames = 0;
                  liveSilenceFrames = 0;
                  liveTurnUserFinalized = true;
                  if (activeFrames >= 4 && chunks.length >= 4) {
                    const wav = encodeWAV(chunks, msg.inputSampleRate || 16000);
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
                      runTrackBCoach(wav, liveUserTextAcc, liveUserBubbleEl, audioUrl);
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
        } catch (micErr) {
          toast(`麦克风开启失败：${micErr.message}`);
          stopLiveSession();
        }
      } else if (msg.type === 'audio_delta') {
        livePlayer.pushBase64PCM(msg.data, msg.sampleRate || 24000);
      } else if (msg.type === 'interrupted') {
        livePlayer.interrupt();
      } else if (msg.type === 'user_transcript') {
        liveUserTextAcc = msg.delta ? (liveUserTextAcc + msg.text) : msg.text;
        const clean = liveUserTextAcc.trim();
        if (clean) {
          if (!liveUserBubbleEl) {
            liveUserBubbleEl = { id: `lu_${Date.now()}`, role: 'user', text: clean };
            const aiIdx = liveAiBubbleEl ? history.indexOf(liveAiBubbleEl) : -1;
            if (aiIdx !== -1) {
              history.splice(aiIdx, 0, liveUserBubbleEl);
            } else {
              history.push(liveUserBubbleEl);
            }
          } else {
            liveUserBubbleEl.text = clean;
            liveUserBubbleEl._placeholder = false;
          }
          renderMessages(true);
        }
        $('live-interim').hidden = false;
        $('live-interim').textContent = `你：${clean}`;
      } else if (msg.type === 'ai_transcript') {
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
        const completedAi = liveAiBubbleEl;
        liveAiBubbleEl = null;
        liveAiTextAcc = '';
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

  async function runTrackBCoach(wav, transcriptHint, targetUserMsg, existingAudioUrl) {
    const audioUrl = existingAudioUrl || URL.createObjectURL(wav.blob);
    const panel = $('coach-panel');
    if (panel) {
      panel.querySelector('#trackb-status')?.remove();
      const statusCard = document.createElement('div');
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
      renderCoachCard(res.result, audioUrl);
    } catch (err) {
      const st = $('trackb-status');
      if (st) {
        st.innerHTML = `<div style="color:var(--amber);font-size:12.5px;">⚠ 侧栏纠音暂未完成：${esc(err?.message || '请求超时')}（不影响左侧实时语音对话）</div>`;
      }
      if (targetUserMsg && targetUserMsg._placeholder) {
        targetUserMsg.text = transcriptHint || '🎙 [语音已发送]';
        targetUserMsg._placeholder = false;
        renderMessages();
      }
    }
  }

  function stopLiveSession() {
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

  // ---------- Dedicated Shadowing Practice Modal ----------
  function openShadowModal(text, sub, lang) {
    shadowTarget = { text, sub, lang: lang === 'ja' ? 'ja' : 'en' };
    $('shadow-ref-text').textContent = text;
    $('shadow-ref-sub').textContent = sub || '';
    $('shadow-result').hidden = true;
    $('shadow-modal').hidden = false;
  }

  function closeShadowModal() {
    if (shadowRecording) {
      shadowRecording = false;
      shadowMic.stop();
      if (shadowRecog) { try { shadowRecog.stop(); } catch (_) {} }
    }
    $('shadow-modal').hidden = true;
  }

  async function toggleShadowRecord() {
    const btn = $('btn-shadow-record');
    if (!shadowRecording) {
      stopTTS();
      shadowTranscript = '';
      await shadowMic.start({ targetSampleRate: 16000 });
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
          targetLang: shadowTarget.lang,
          audioBase64: wav.base64,
          audioMime: 'audio/wav',
          transcript: shadowTranscript
        })
      });
      const r = res.result;
      out.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;">
          <strong style="font-size:18px;color:${r.passed ? 'var(--green)' : 'var(--amber)'};">
            ${r.passed ? '🎉 跟读通关' : '💪 继续加油'} · ${r.score} 分
          </strong>
          <button class="tiny-btn" id="sh-play-self">▶ 听自己的跟读</button>
        </div>
        <div style="font-size:13px;">${esc(r.feedback)}</div>
        ${(r.issues || []).map((it) => `
          <div class="issue-item">
            <div><strong>${esc(it.word)}</strong> <span class="issue-ipa">${esc(it.standard || '')}</span></div>
            <div class="muted">${esc(it.tip)}</div>
          </div>
        `).join('')}
      `;
      $('sh-play-self')?.addEventListener('click', () => new Audio(selfUrl).play().catch(() => {}));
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
    if (!key) {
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

  // ---------- Settings ----------
  function populateSettings(cfg, detectedProxy) {
    settings = cfg;
    mode = cfg.mode || 'turn';
    document.querySelectorAll('#lang-switch .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.lang === cfg.targetLang));
    document.querySelectorAll('#mode-pills .mode-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
    $('level-select').value = cfg.level || 'intermediate';
    $('feedback-style').value = cfg.feedbackStyle || 'sage';
    $('chk-show-zh').checked = cfg.showTranslation !== false;
    if ($('chk-mentor-memory')) $('chk-mentor-memory').checked = cfg.enableMentorMemory !== false;

    $('set-engine').value = cfg.engine || 'auto';
    $('set-gemini-key').value = cfg.gemini?.apiKey || '';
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

    $('set-openai-key').value = cfg.openai?.apiKey || '';
    $('set-openai-url').value = cfg.openai?.baseUrl || 'https://api.openai.com/v1';
    $('set-openai-rt').value = cfg.openai?.realtimeModel || 'gpt-4o-realtime-preview';
    $('set-openai-voice').value = cfg.openai?.voice || 'coral';

    $('set-deepseek-key').value = cfg.deepseek?.apiKey || '';
    $('set-deepseek-model').value = cfg.deepseek?.model || 'deepseek-chat';
    $('set-deepseek-url').value = cfg.deepseek?.baseUrl || 'https://api.deepseek.com/v1';

    $('set-accent').value = cfg.englishAccent || 'us';
    $('set-rate').value = String(cfg.speechRate || 1);
    $('set-proxy').value = cfg.proxyUrl || '';
    $('proxy-info').textContent = detectedProxy
      ? `已自动检测到系统代理：${detectedProxy}`
      : '当前未检测到系统代理（直连模式）';
  }

  function collectSettings() {
    return {
      ...settings,
      engine: $('set-engine').value,
      mode,
      level: $('level-select').value,
      feedbackStyle: $('feedback-style').value,
      enableMentorMemory: $('chk-mentor-memory') ? $('chk-mentor-memory').checked : (settings?.enableMentorMemory !== false),
      showTranslation: $('chk-show-zh').checked,
      englishAccent: $('set-accent').value,
      speechRate: Number($('set-rate').value) || 1.0,
      proxyUrl: $('set-proxy').value.trim(),
      gemini: {
        apiKey: $('set-gemini-key').value.trim(),
        liveModel: $('set-gemini-live').value.trim() || 'gemini-4-live',
        coachModel: $('set-gemini-coach').value.trim() || 'gemini-3.8-flash',
        voice: $('set-gemini-voice').value
      },
      openai: {
        apiKey: $('set-openai-key').value.trim(),
        baseUrl: $('set-openai-url').value.trim() || 'https://api.openai.com/v1',
        realtimeModel: $('set-openai-rt').value.trim() || 'gpt-4o-realtime-preview',
        coachModel: settings?.openai?.coachModel || 'gpt-4o-mini',
        voice: $('set-openai-voice').value
      },
      deepseek: {
        apiKey: $('set-deepseek-key').value.trim(),
        baseUrl: $('set-deepseek-url').value.trim() || 'https://api.deepseek.com/v1',
        model: $('set-deepseek-model').value.trim() || 'deepseek-chat'
      }
    };
  }

  async function saveSettings(silent = false) {
    const res = await api('/api/settings', { method: 'POST', body: JSON.stringify(collectSettings()) });
    settings = res.settings;
    liveReady = Boolean(res.liveReady);
    updateModeBanner();
    if (!silent) toast('设置已保存');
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
            <div class="muted">${dateStr ? `${dateStr} · ` : ''}${esc(rec.scenarioTitle || '')} · 对话 ${rec.turnCount || 0} 轮 · 发音均分 ${rec.avgScore || 80} 分</div>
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

  async function loadReflections() {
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
        saveSettings(true);
      });
    });

    document.querySelectorAll('#mode-pills .mode-btn').forEach((b) => {
      b.addEventListener('click', () => {
        stopLiveSession();
        mode = b.dataset.mode;
        document.querySelectorAll('#mode-pills .mode-btn').forEach((x) => x.classList.toggle('active', x === b));
        updateModeBanner();
        saveSettings(true);
      });
    });

    $('level-select').addEventListener('change', () => saveSettings(true));
    $('feedback-style').addEventListener('change', () => saveSettings(true));
    $('chk-show-zh').addEventListener('change', (e) => { e.target.blur(); renderMessages(); saveSettings(true); });
    $('btn-reflect-session')?.addEventListener('click', (e) => { e.currentTarget.blur(); generateSessionReflection(); });
    $('btn-close-reflection')?.addEventListener('click', () => { $('reflection-modal').hidden = true; });
    $('reflection-modal')?.addEventListener('click', (e) => { if (e.target === $('reflection-modal')) $('reflection-modal').hidden = true; });
    $('chk-mentor-memory')?.addEventListener('change', async (e) => {
      e.target.blur();
      await saveSettings(true);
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

    // Settings
    $('btn-save-settings').addEventListener('click', () => saveSettings(false));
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
