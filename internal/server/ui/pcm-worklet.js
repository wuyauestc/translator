class EchoTalkPCMProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetSampleRate = options?.processorOptions?.targetSampleRate || 16000;
    this.ratio = sampleRate / this.targetSampleRate;
    this.phase = 0;
    this.outBuf = [];
    this.chunkSize = Math.round(this.targetSampleRate * 0.08); // ~80ms chunks
    this.sumSq = 0;
    this.sampleCount = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const ch = input[0];

    for (let i = 0; i < ch.length; i++) {
      this.sumSq += ch[i] * ch[i];
    }
    this.sampleCount += ch.length;

    while (this.phase < ch.length) {
      const idx = Math.floor(this.phase);
      const s = Math.max(-1, Math.min(1, ch[idx]));
      this.outBuf.push(s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff));
      this.phase += this.ratio;
    }
    this.phase -= ch.length;

    if (this.outBuf.length >= this.chunkSize) {
      const int16 = new Int16Array(this.outBuf.splice(0, this.chunkSize));
      const rms = this.sampleCount > 0 ? Math.sqrt(this.sumSq / this.sampleCount) : 0;
      this.sumSq = 0;
      this.sampleCount = 0;
      this.port.postMessage({ pcm: int16.buffer, rms }, [int16.buffer]);
    }
    return true;
  }
}

registerProcessor('echotalk-pcm-processor', EchoTalkPCMProcessor);
