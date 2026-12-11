/* Copyright 2026 OPPO
 * SPDX-License-Identifier: Apache-2.0 */

// Keep fractional resampling and capture time continuous across browser callbacks.
// Packet send time is deliberately not used as the end time of recorded audio.
export class Pcm16Capture {
  constructor(sourceRate, targetRate = 16000) {
    this.sourceRate = sourceRate;
    this.targetRate = targetRate;
    this.reset();
  }

  reset() {
    this.inputSamples = 0;
    this.outputSamples = 0;
    this.tail = new Float32Array(0);
    this.startMs = null;
    this.clockAnchorMs = null;
    this.lastCallbackMs = null;
    this.lastEndTs = 0;
    this.clockCorrections = 0;
  }

  push(input, callbackMs, muted = false, monotonicMs = callbackMs) {
    const discontinuity = this.lastCallbackMs !== null
      && (monotonicMs - this.lastCallbackMs > 250 || monotonicMs < this.lastCallbackMs);
    if (discontinuity) this.reset();
    this.lastCallbackMs = monotonicMs;
    if (this.startMs === null) {
      this.startMs = monotonicMs - input.length * 1000 / this.sourceRate;
      this.clockAnchorMs = callbackMs - monotonicMs;
    }
    const nextInputSamples = this.inputSamples + input.length;
    const nextOutputSamples = Math.floor(nextInputSamples * this.targetRate / this.sourceRate);
    const output = new Int16Array(nextOutputSamples - this.outputSamples);
    const sampleAt = index => index < 0
      ? (this.tail[this.tail.length + index] || 0)
      : (input[index] ?? input[input.length - 1] ?? 0);
    for (let index = 0; index < output.length; index++) {
      const position = (this.outputSamples + index) * this.sourceRate / this.targetRate - this.inputSamples;
      const firstIndex = Math.floor(position);
      const fraction = position - firstIndex;
      const first = sampleAt(firstIndex);
      const second = sampleAt(firstIndex + 1);
      const value = muted ? 0 : first + (second - first) * fraction;
      output[index] = Math.max(-32768, Math.min(32767, Math.round(value * 32767)));
    }
    // Fractional output counts can leave more than one source sample pending
    // (e.g. two samples for 48 kHz -> 16 kHz). Preserve the whole boundary.
    const keep = Math.ceil(this.sourceRate / this.targetRate) + 1;
    const joined = new Float32Array(this.tail.length + input.length);
    joined.set(this.tail);
    joined.set(input, this.tail.length);
    this.tail = joined.slice(-keep);
    this.inputSamples = nextInputSamples;
    this.outputSamples = nextOutputSamples;
    const predictedEnd = this.startMs + this.outputSamples * 1000 / this.targetRate;
    const driftMs = monotonicMs - predictedEnd;
    // Calibrate sustained drift while preserving exact fractional sample counts.
    // A callback observation is separate from the later packet-send clock.
    if (Math.abs(driftMs) > 50) {
      this.startMs += driftMs * 0.1;
      this.clockCorrections += 1;
    }
    const endMonotonicMs = this.startMs + this.outputSamples * 1000 / this.targetRate;
    const endTs = Math.max(this.lastEndTs, this.clockAnchorMs + endMonotonicMs);
    this.lastEndTs = endTs;
    return {
      data: output.buffer,
      endTs,
      endMonotonicMs,
      driftMs,
      discontinuity,
    };
  }
}
