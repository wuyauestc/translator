// EchoTalk Dual-Track Anti-Aliasing PCM Processor
// Uses a low-pass box/triangle anti-aliasing pre-filter + linear interpolation before downsampling
// so fricatives (/s/, /θ/, /ʃ/) and plosives are preserved cleanly for acoustic measurement.
class EchoTalkPCMProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetSampleRate = options?.processorOptions?.targetSampleRate || 16000;
    this.ratio = sampleRate / this.targetSampleRate;
    this.phase = 0;
    this.prevSample = 0;
    this.lpState = 0;
    // Simple 1-pole IIR anti-aliasing low-pass tuned near Nyquist of targetSampleRate (~7kHz for 16kHz)
    const cutoff = Math.min(this.targetSampleRate * 0.44, sampleRate * 0.45);
    const rc = 1.0 / (2.0 * Math.PI * cutoff);
    const dt = 1.0 / sampleRate;
    this.lpAlpha = this.ratio > 1.05 ? dt / (rc + dt) : 1.0;

    this.outBuf = [];
    this.chunkSize = Math.round(this.targetSampleRate * 0.08); // ~80ms chunks
    this.sumSq = 0;
    this.sampleCount = 0;
    this.peak = 0;
    this.clipped = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const ch = input[0];
    const n = ch.length;

    // Apply anti-aliasing low-pass filter on incoming hardware-rate buffer
    const filtered = new Float32Array(n);
    const a = this.lpAlpha;
    let y = this.lpState;
    for (let i = 0; i < n; i++) {
      const x = ch[i];
      const ax = x < 0 ? -x : x;
      if (ax > this.peak) this.peak = ax;
      if (ax >= 0.995) this.clipped++;
      this.sumSq += x * x;
      y = y + a * (x - y);
      filtered[i] = y;
    }
    this.lpState = y;
    this.sampleCount += n;

    // Linear-interpolation resampling from filtered hardware stream -> targetSampleRate
    while (this.phase < n) {
      const idx = Math.floor(this.phase);
      const frac = this.phase - idx;
      const s0 = idx === 0 ? this.prevSample : filtered[idx - 1];
      const s1 = filtered[idx];
      const interp = s0 + (s1 - s0) * frac;
      const clamped = Math.max(-1, Math.min(1, interp));
      this.outBuf.push(clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff));
      this.phase += this.ratio;
    }
    this.prevSample = filtered[n - 1];
    this.phase -= n;

    if (this.outBuf.length >= this.chunkSize) {
      const int16 = new Int16Array(this.outBuf.splice(0, this.chunkSize));
      const rms = this.sampleCount > 0 ? Math.sqrt(this.sumSq / this.sampleCount) : 0;
      const peak = this.peak;
      const clipped = this.clipped;
      this.sumSq = 0;
      this.sampleCount = 0;
      this.peak = 0;
      this.clipped = 0;
      this.port.postMessage(
        { pcm: int16.buffer, rms, peak, clipped },
        [int16.buffer]
      );
    }
    return true;
  }
}

registerProcessor('echotalk-pcm-processor', EchoTalkPCMProcessor);
