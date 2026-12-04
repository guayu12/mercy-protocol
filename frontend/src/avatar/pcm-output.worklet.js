// Shared by negotiated StepFun streams and complete media responses. Gain is applied after decoding.
const QUIET_GAIN = 10 ** (9 / 20);
const PEAK_CEILING = 10 ** (-1.5 / 20);
// Three fractional phases between adjacent samples. Windowed sinc with unity DC gain.
const PHASES = [0.25, 0.5, 0.75].map(phase => {
  const taps = Array.from({length:12}, (_, tap) => {
    const d = tap - 5 - phase;
    return Math.sin(Math.PI * d) / (Math.PI * d) * (0.5 + 0.5 * Math.cos(Math.PI * d / 6));
  });
  const sum = taps.reduce((a, b) => a + b);
  return taps.map(value => value / sum);
});
function reconstructedPeak(samples, frames, peak) {
  for (let i = 0; i + 1 < frames; i++) {
    for (const taps of PHASES) {
      let value = 0;
      for (let k = 0; k < taps.length; k++) {
        const index = Math.max(0, Math.min(frames - 1, i + k - 5));
        value += samples[index] * taps[k];
      }
      peak = Math.max(peak, Math.abs(value));
    }
  }
  return peak;
}
class StepVoiceLevel {
  constructor() {
    this.gain = QUIET_GAIN;
    this.release = 1 - Math.exp(-1 / (sampleRate * 0.28));
  }

  apply(channels, frames) {
    if (!frames) return;
    let peak = 0;
    for (const samples of channels) {
      for (let i = 0; i < frames; i++) peak = Math.max(peak, Math.abs(samples[i]));
    }
    if (peak > 0.2) {
      for (const samples of channels) peak = reconstructedPeak(samples, frames, peak);
    }
    // Quiet speech retains its dynamics; taper boost on strong blocks and protect peaks.
    const target = peak > 0.2
      ? Math.min(PEAK_CEILING / peak, Math.max(1, QUIET_GAIN * (0.2 / peak) ** 0.8))
      : QUIET_GAIN;
    this.gain = Math.min(this.gain, target);
    for (let i = 0; i < frames; i++) {
      this.gain += (target - this.gain) * this.release;
      for (const samples of channels) samples[i] *= this.gain;
    }
  }
}

class StepMediaOutput extends AudioWorkletProcessor {
  constructor() {
    super();
    this.level = new StepVoiceLevel();
  }

  process(inputs, outputs) {
    const input = inputs[0], output = outputs[0];
    for (let c = 0; c < output.length; c++) {
      const source = input[c];
      if (source) output[c].set(source);
    }
    this.level.apply(output, output[0]?.length ?? 0);
    return true;
  }
}
registerProcessor("mercy-step-level", StepMediaOutput);

// All cursors count source samples actually copied into an audio rendering quantum.
class NarrationOutput extends AudioWorkletProcessor {
  constructor() {
    super();
    this.level = new StepVoiceLevel();
    this.chunks = [];
    this.offset = 0;
    this.queued = 0;
    this.rendered = 0;
    this.lastReport = 0;
    this.buffering = true;
    this.complete = false;
    this.tailReady = false;
    this.tailReported = false;
    this.port.onmessage = ({data}) => {
      if (data === null) this.complete = true;
      else if (data === "tail_ready") this.tailReady = true;
      else {
        this.chunks.push(data);
        this.queued += data.length;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    const threshold = this.rendered ? sampleRate * 1.5 : sampleRate * 0.5;
    // Stay alive while waiting for the provider's terminal frame, including after the tail renders.
    if (!this.queued && !this.complete && (!this.tailReady || this.tailReported)) {
      this.buffering = true;
      return true;
    }
    if (this.buffering && !this.complete && !this.tailReady && this.queued < threshold) return true;
    this.buffering = false;
    const first = this.rendered === 0;
    let cursor = 0;
    while (cursor < out.length && this.chunks.length) {
      const chunk = this.chunks[0];
      const count = Math.min(chunk.length - this.offset, out.length - cursor);
      for (let i = 0; i < count; i++) out[cursor + i] = chunk[this.offset + i] / 32768;
      this.offset += count;
      this.rendered += count;
      this.queued -= count;
      cursor += count;
      if (this.offset === chunk.length) {
        this.chunks.shift();
        this.offset = 0;
      }
    }
    this.level.apply(outputs[0], cursor);
    if (first && cursor) this.port.postMessage({type:"started", frames:this.rendered});
    if (this.rendered - this.lastReport >= sampleRate / 10) {
      this.lastReport = this.rendered;
      this.port.postMessage({type:"progress", frames:this.rendered});
    }
    if (!this.queued && this.tailReady && !this.tailReported) {
      this.tailReported = true;
      this.port.postMessage({type:"tail_rendered", frames:this.rendered});
    }
    if (!this.queued && this.complete) {
      this.port.postMessage({type:"drained", frames:this.rendered});
      return false;
    }
    if (cursor < out.length) this.buffering = true;
    return true;
  }
}

registerProcessor("mercy-narration", NarrationOutput);
