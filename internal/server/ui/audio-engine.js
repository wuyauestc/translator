window.EchoAudio = (function () {
  function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let bin = '';
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
    }
    return btoa(bin);
  }

  function base64ToInt16Array(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Int16Array(bytes.buffer);
  }

  function encodeWAV(int16Chunks, sampleRate = 16000) {
    let totalSamples = 0;
    for (const c of int16Chunks) totalSamples += c.length;
    const byteLength = totalSamples * 2;
    const buf = new ArrayBuffer(44 + byteLength);
    const view = new DataView(buf);

    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };

    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + byteLength, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, byteLength, true);

    let offset = 44;
    for (const chunk of int16Chunks) {
      for (let i = 0; i < chunk.length; i++) {
        view.setInt16(offset, chunk[i], true);
        offset += 2;
      }
    }
    return {
      blob: new Blob([buf], { type: 'audio/wav' }),
      base64: arrayBufferToBase64(buf),
      durationSec: totalSamples / sampleRate
    };
  }

  // Gapless real-time PCM16 speaker queue with instant barge-in interrupt
  class PCMPlayer {
    constructor() {
      this.ctx = null;
      this.nextTime = 0;
      this.sources = new Set();
      this.onPlayingChange = () => {};
    }

    _ensureCtx(sampleRate = 24000) {
      if (!this.ctx || this.ctx.state === 'closed') {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        try {
          this.ctx = new AudioCtx({ sampleRate });
        } catch (_) {
          this.ctx = new AudioCtx();
        }
        this.nextTime = this.ctx.currentTime;
      }
      if (this.ctx.state === 'suspended') {
        this.ctx.resume().catch(() => {});
      }
    }

    // Must be called synchronously inside a user click gesture so Safari/Chrome never suspend playback
    unlock(sampleRate = 24000) {
      this._ensureCtx(sampleRate);
    }

    pushBase64PCM(b64, sampleRate = 24000) {
      this._ensureCtx(sampleRate);
      const int16 = base64ToInt16Array(b64);
      if (int16.length === 0) return { scheduled: false, outputDelayMs: 0 };
      const float32 = new Float32Array(int16.length);
      for (let i = 0; i < int16.length; i++) {
        float32[i] = int16[i] / 32768;
      }
      const audioBuf = this.ctx.createBuffer(1, float32.length, sampleRate);
      audioBuf.getChannelData(0).set(float32);

      const src = this.ctx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(this.ctx.destination);

      const now = this.ctx.currentTime;
      if (this.nextTime < now + 0.02) {
        this.nextTime = now + 0.04;
      }
      const scheduledCtxTime = this.nextTime;
      src.start(scheduledCtxTime);
      this.nextTime += audioBuf.duration;

      const queueWaitSec = Math.max(0, scheduledCtxTime - now);
      const hwLatencySec = (Number(this.ctx.baseLatency) || 0) + (Number(this.ctx.outputLatency) || 0);
      const outputDelayMs = Number(((queueWaitSec + hwLatencySec) * 1000).toFixed(1));

      const wasEmpty = this.sources.size === 0;
      this.sources.add(src);
      if (wasEmpty) this.onPlayingChange(true);
      src.onended = () => {
        this.sources.delete(src);
        if (this.sources.size === 0) this.onPlayingChange(false);
      };
      return { scheduled: true, outputDelayMs, activeSources: this.sources.size };
    }

    activeSourceCount() {
      return this.sources.size;
    }

    interrupt() {
      for (const s of this.sources) {
        try { s.stop(); } catch (_) {}
      }
      this.sources.clear();
      if (this.ctx) this.nextTime = this.ctx.currentTime;
      this.onPlayingChange(false);
    }

    close() {
      this.interrupt();
      if (this.ctx && this.ctx.state !== 'closed') {
        this.ctx.close().catch(() => {});
      }
      this.ctx = null;
    }
  }

  // Real-time Microphone PCM16 capturer + optional VAD turn clipper
  class MicCapture {
    constructor() {
      this.stream = null;
      this.ctx = null;
      this.node = null;
      this.source = null;
      this.sampleRate = 16000;
      this.chunks = [];
      this.active = false;
    }

    async start({ targetSampleRate = 16000, onPCM, onRMS } = {}) {
      this.stop();
      this.sampleRate = targetSampleRate;
      this.chunks = [];

      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          // CRITICAL: disable autoGainControl so macOS/Chrome does NOT boost people talking 2-3 meters away!
          autoGainControl: false,
          channelCount: 1
        }
      });

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
      if (this.ctx.state === 'suspended') {
        await this.ctx.resume().catch(() => {});
      }
      this.source = this.ctx.createMediaStreamSource(this.stream);
      this.silentGain = this.ctx.createGain();
      this.silentGain.gain.value = 0;
      this.silentGain.connect(this.ctx.destination);
      this.active = true;

      if (this.ctx.audioWorklet) {
        try {
          await this.ctx.audioWorklet.addModule('/pcm-worklet.js');
          this.node = new AudioWorkletNode(this.ctx, 'echotalk-pcm-processor', {
            processorOptions: { targetSampleRate }
          });
          this.node.port.onmessage = (ev) => {
            if (!this.active) return;
            const int16 = new Int16Array(ev.data.pcm);
            this.chunks.push(int16);
            const meta = {
              rms: ev.data.rms || 0,
              peak: ev.data.peak || 0,
              clipped: ev.data.clipped || 0
            };
            if (onRMS) onRMS(meta.rms, meta);
            if (onPCM) onPCM(int16, arrayBufferToBase64(int16.buffer), meta.rms, meta);
          };
          this.source.connect(this.node);
          this.node.connect(this.silentGain);
          return;
        } catch (_) {
          // Fall back to ScriptProcessor below
        }
      }

      // ScriptProcessor fallback (Safari/older engines)
      const ratio = this.ctx.sampleRate / targetSampleRate;
      let phase = 0;
      this.node = this.ctx.createScriptProcessor(4096, 1, 1);
      this.node.onaudioprocess = (ev) => {
        if (!this.active) return;
        const ch = ev.inputBuffer.getChannelData(0);
        let sumSq = 0;
        let peak = 0;
        let clipped = 0;
        for (let i = 0; i < ch.length; i++) {
          const x = ch[i];
          const ax = x < 0 ? -x : x;
          if (ax > peak) peak = ax;
          if (ax >= 0.995) clipped++;
          sumSq += x * x;
        }
        const rms = Math.sqrt(sumSq / ch.length);
        const out = [];
        while (phase < ch.length) {
          const idx = Math.floor(phase);
          const frac = phase - idx;
          const s0 = ch[idx];
          const s1 = ch[Math.min(ch.length - 1, idx + 1)];
          const s = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
          out.push(s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff));
          phase += ratio;
        }
        phase -= ch.length;
        const int16 = new Int16Array(out);
        this.chunks.push(int16);
        const meta = { rms, peak, clipped };
        if (onRMS) onRMS(rms, meta);
        if (onPCM) onPCM(int16, arrayBufferToBase64(int16.buffer), rms, meta);
      };
      this.source.connect(this.node);
      this.node.connect(this.silentGain);
    }

    flushRecordedWAV() {
      if (this.chunks.length === 0) return null;
      const wav = encodeWAV(this.chunks, this.sampleRate);
      this.chunks = [];
      return wav;
    }

    stop() {
      this.active = false;
      const wav = this.chunks.length > 0 ? encodeWAV(this.chunks, this.sampleRate) : null;
      this.chunks = [];
      if (this.node) {
        try { this.node.disconnect(); } catch (_) {}
        this.node = null;
      }
      if (this.silentGain) {
        try { this.silentGain.disconnect(); } catch (_) {}
        this.silentGain = null;
      }
      if (this.source) {
        try { this.source.disconnect(); } catch (_) {}
        this.source = null;
      }
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      if (this.ctx && this.ctx.state !== 'closed') {
        this.ctx.close().catch(() => {});
        this.ctx = null;
      }
      return wav;
    }
  }

  // Broadcast TTS player with pitch-preserved slow speed, WebAudio autoplay-expiration rescue & strict offline guard
  let activeAudioEl = null;
  let activeWebAudioSrc = null;
  let ttsAudioCtx = null;
  let globalOfflineStrict = false;

  function unlockTTS() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!ttsAudioCtx || ttsAudioCtx.state === 'closed') {
      try { ttsAudioCtx = new AudioCtx(); } catch (_) { return; }
    }
    if (ttsAudioCtx.state === 'suspended') {
      ttsAudioCtx.resume().catch(() => {});
    }
  }

  if (typeof window !== 'undefined' && window.addEventListener) {
    const autoUnlock = () => unlockTTS();
    window.addEventListener('pointerdown', autoUnlock, { passive: true });
    window.addEventListener('keydown', autoUnlock, { passive: true });
  }

  function setOfflineStrict(enabled) {
    globalOfflineStrict = Boolean(enabled);
  }

  function stopTTS() {
    if (activeWebAudioSrc) {
      try { activeWebAudioSrc.stop(); } catch (_) {}
      activeWebAudioSrc = null;
    }
    if (activeAudioEl) {
      try { activeAudioEl.pause(); activeAudioEl.src = ''; } catch (_) {}
      activeAudioEl = null;
    }
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  }

  async function playUrlViaWebAudio(url, finalRate) {
    unlockTTS();
    if (!ttsAudioCtx) throw new Error('no AudioContext');
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const arr = await resp.arrayBuffer();
    const buf = await ttsAudioCtx.decodeAudioData(arr);
    await new Promise((resolve) => {
      const src = ttsAudioCtx.createBufferSource();
      src.buffer = buf;
      src.playbackRate.value = finalRate;
      src.connect(ttsAudioCtx.destination);
      activeWebAudioSrc = src;
      src.onended = () => {
        if (activeWebAudioSrc === src) activeWebAudioSrc = null;
        resolve();
      };
      src.start(0);
    });
  }

  async function speakTTS({ text, lang = 'en', accent = 'us', rate = 1.0, slow = false, offlineStrict } = {}) {
    const clean = String(text || '').trim();
    if (!clean) return { ok: false, reason: 'empty' };
    stopTTS();
    const strict = typeof offlineStrict === 'boolean' ? offlineStrict : globalOfflineStrict;
    const finalRate = slow ? Math.max(0.68, Number((rate * 0.75).toFixed(2))) : rate;
    const url = `/api/tts?lang=${encodeURIComponent(lang)}&accent=${encodeURIComponent(accent)}&text=${encodeURIComponent(clean.slice(0, 320))}`;
    try {
      const audio = new Audio(url);
      activeAudioEl = audio;
      audio.playbackRate = finalRate;
      if ('preservesPitch' in audio) audio.preservesPitch = true;
      if ('webkitPreservesPitch' in audio) audio.webkitPreservesPitch = true;
      await new Promise((resolve, reject) => {
        audio.onended = resolve;
        audio.onerror = () => reject(new Error('tts play error'));
        audio.play().catch(reject);
      });
      return { ok: true, backend: 'api-tts' };
    } catch (err) {
      // Rescue delayed auto-play replies (e.g. after 6-8s local LLM turn) when browser blocks HTMLAudioElement with NotAllowedError!
      if (err && err.name === 'NotAllowedError') {
        try {
          await playUrlViaWebAudio(url, finalRate);
          return { ok: true, backend: 'api-tts-webaudio' };
        } catch (_) {}
      }
    }

    // Phase 2.5 Strict Offline Anti-Leakage:
    // Under OfflineStrict, NEVER fall back to browser speechSynthesis cloud/non-local voices!
    // (Local Go /api/tts already uses local-kokoro -> offline macOS `say` directly.)
    if (strict) {
      return { ok: false, blockedOffline: true, reason: 'offline_strict_no_browser_fallback' };
    }

    if ('speechSynthesis' in window) {
      await new Promise((resolve) => {
        const u = new SpeechSynthesisUtterance(clean.slice(0, 320));
        u.lang = lang === 'ja' ? 'ja-JP' : (accent === 'uk' ? 'en-GB' : 'en-US');
        u.rate = finalRate;
        const voices = window.speechSynthesis.getVoices() || [];
        const good = voices.find((v) =>
          v.lang.toLowerCase().startsWith(u.lang.toLowerCase().slice(0, 2)) &&
          /google|siri|enhanced|premium|natural/i.test(v.name)
        );
        if (good) u.voice = good;
        u.onend = resolve;
        u.onerror = resolve;
        window.speechSynthesis.speak(u);
      });
      return { ok: true, backend: 'browser-speech-synthesis' };
    }
    return { ok: false, reason: 'unavailable' };
  }

  // Sequentially play user's original recording -> 380ms pause -> standard native TTS for ear training
  async function compareSelfAndTTS({ selfAudioUrl, text, lang = 'en', accent = 'us', rate = 1.0, offlineStrict, onPhase } = {}) {
    stopTTS();
    if (selfAudioUrl) {
      if (onPhase) onPhase('self');
      try {
        await new Promise((resolve) => {
          const a = new Audio(selfAudioUrl);
          activeAudioEl = a;
          a.onended = resolve;
          a.onerror = resolve;
          a.play().catch(resolve);
        });
      } catch (_) {}
      await new Promise((r) => setTimeout(r, 380));
    }
    if (text) {
      if (onPhase) onPhase('std');
      await speakTTS({ text, lang, accent, rate, offlineStrict });
    }
    if (onPhase) onPhase('done');
  }

  function boostPCM(int16, gain = 2.0) {
    const out = new Int16Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
      let v = Math.round(int16[i] * gain);
      if (v > 32767) v = 32767;
      else if (v < -32768) v = -32768;
      out[i] = v;
    }
    return out;
  }

  // Normalize a raw unclipped measurement WAV softly to -3dBFS ONLY if quiet, NEVER hard-clipping fricatives!
  function prepareMeasurementWAV(rawChunks, sampleRate = 16000) {
    let peak = 1;
    for (const c of rawChunks) {
      for (let i = 0; i < c.length; i++) {
        const a = Math.abs(c[i]);
        if (a > peak) peak = a;
      }
    }
    const peakNorm = peak / 32768;
    // Gentle peak-safe normalization (cap gain at 2.4x and peak at 0.85 so zero samples clip)
    const gain = peakNorm > 0.005 && peakNorm < 0.35 ? Math.min(2.4, 0.72 / peakNorm) : 1.0;
    const finalChunks = gain > 1.05 ? rawChunks.map((c) => boostPCM(c, gain)) : rawChunks;
    const wav = encodeWAV(finalChunks, sampleRate);
    wav.rawPeak = Number(peakNorm.toFixed(4));
    wav.appliedGain = Number(gain.toFixed(2));
    return wav;
  }

  function makeQuietTailBase64(sampleCount) {
    const out = new Int16Array(sampleCount);
    // Tiny -65dB natural comfort dither so server VAD recognizes clean room silence
    for (let i = 0; i < sampleCount; i++) {
      out[i] = (i & 1) ? 4 : -4;
    }
    return arrayBufferToBase64(out.buffer);
  }

  return {
    arrayBufferToBase64,
    boostPCM,
    prepareMeasurementWAV,
    makeQuietTailBase64,
    encodeWAV,
    PCMPlayer,
    MicCapture,
    unlockTTS,
    setOfflineStrict,
    speakTTS,
    compareSelfAndTTS,
    stopTTS
  };
})();
