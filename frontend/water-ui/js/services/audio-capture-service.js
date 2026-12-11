/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../core/store.js';
import { Pcm16Capture } from './pcm-capture.js';

let pendingDrainedChunks = [];

function discardBufferedAudio() {
  S.audioChunks = [];
  pendingDrainedChunks = [];
}

export function resetAudioCaptureInterval() {
  S.capturePcm?.reset();
  S.audioCaptureEpoch = Number(S.audioCaptureEpoch || 0) + 1;
  discardBufferedAudio();
  S.audioCaptureEndTs = 0;
  S.audioCaptureEndMonotonicMs = 0;
}

export function resampleToInt16(samples, sourceRate, targetRate) {
  if (sourceRate === targetRate) return float32ToInt16(samples);
  const ratio = sourceRate / targetRate;
  const output = new Int16Array(Math.floor(samples.length / ratio));
  for (let index = 0; index < output.length; index++) {
    const sourceIndex = index * ratio;
    const floor = Math.floor(sourceIndex);
    const fraction = sourceIndex - floor;
    const first = samples[floor] || 0;
    const second = samples[Math.min(floor + 1, samples.length - 1)] || 0;
    output[index] = Math.max(
      -32768,
      Math.min(32767, Math.round((first + (second - first) * fraction) * 32767)),
    );
  }
  return output.buffer;
}

function float32ToInt16(samples) {
  const output = new Int16Array(samples.length);
  for (let index = 0; index < samples.length; index++) {
    output[index] = Math.max(-32768, Math.min(32767, Math.round(samples[index] * 32767)));
  }
  return output.buffer;
}

export function pushAudioChunk(chunk, endTs = 0, endMonotonicMs = performance.now()) {
  S.audioChunks.push({ data: chunk, endTs, endMonotonicMs });
  S.audioCaptureEndTs = endTs;
  S.audioCaptureEndMonotonicMs = endMonotonicMs;
  const maxBufferedBytes = 16000 * 2 * 0.5;
  let bufferedBytes = S.audioChunks.reduce((total, item) => total + item.data.byteLength, 0);
  while (S.audioChunks.length > 1 && bufferedBytes > maxBufferedBytes) {
    const removedBytes = S.audioChunks.shift().data.byteLength;
    bufferedBytes -= removedBytes;
  }
}

export function drainAudio(commit = true) {
  pendingDrainedChunks = [];
  const now = performance.now();
  while (S.audioChunks.length && now - S.audioChunks[0].endMonotonicMs > 500) {
    S.audioChunks.shift();
  }
  if (S.audioChunks.length === 0) {
    S.drainedAudioEndTs = 0;
    S.drainedAudioCaptureAgeMs = 0;
    return new ArrayBuffer(0);
  }
  // Clock calibration can shift adjacent timestamps by a few milliseconds.
  // Only split a real capture interruption, using the capture's 250ms threshold.
  let count = 1;
  while (count < S.audioChunks.length) {
    const previous = S.audioChunks[count - 1];
    const next = S.audioChunks[count];
    const nextStart = next.endTs - next.data.byteLength * 1000 / (16000 * 2);
    if (previous.endTs && next.endTs && Math.abs(nextStart - previous.endTs) > 250) break;
    count += 1;
  }
  const chunks = S.audioChunks.slice(0, count);
  const total = chunks.reduce((sum, chunk) => sum + chunk.data.byteLength, 0);
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(new Uint8Array(chunk.data), offset);
    offset += chunk.data.byteLength;
  }
  if (commit) S.audioChunks.splice(0, count);
  else pendingDrainedChunks = chunks;
  S.drainedAudioEndTs = Math.round(chunks[chunks.length - 1].endTs || 0);
  S.drainedAudioCaptureAgeMs = Math.max(0, performance.now() - chunks[chunks.length - 1].endMonotonicMs);
  return merged.buffer;
}

export function commitDrainedAudio() {
  // A send acknowledges the prepared batch, even if it crossed the expiry
  // boundary. Re-draining could consume the next packet across a capture gap.
  S.audioChunks = S.audioChunks.filter(chunk => !pendingDrainedChunks.includes(chunk));
  pendingDrainedChunks = [];
}

export function getBrowserAudioConstraints() {
  return {
    sampleRate: { ideal: 16000 },
    channelCount: { ideal: 1 },
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  };
}

export function startAudioCapturePipeline(mediaStream) {
  const audioTrack = mediaStream?.getAudioTracks()[0];
  if (!audioTrack) return false;

  const nativeRate = audioTrack.getSettings().sampleRate || 48000;
  S.audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: nativeRate });
  if (!S.playbackCtx || S.playbackCtx.state === 'closed') {
    S.playbackCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (S.audioCtx.state === 'suspended') S.audioCtx.resume().catch(() => {});
  if (S.playbackCtx.state === 'suspended') S.playbackCtx.resume().catch(() => {});

  const source = S.audioCtx.createMediaStreamSource(mediaStream);
  const gainNode = S.audioCtx.createGain();
  gainNode.gain.value = S.micSensitivityValue;
  const highpass = S.audioCtx.createBiquadFilter();
  highpass.type = 'highpass';
  highpass.frequency.value = 80;
  highpass.Q.value = 0.7;
  const compressor = S.audioCtx.createDynamicsCompressor();
  compressor.threshold.value = -30;
  compressor.knee.value = 20;
  compressor.ratio.value = 8;
  compressor.attack.value = 0.005;
  compressor.release.value = 0.1;
  const scriptNode = S.audioCtx.createScriptProcessor(1024, 1, 1);
  const pcmCapture = new Pcm16Capture(S.audioCtx.sampleRate);
  S.capturePcm = pcmCapture;
  resetAudioCaptureInterval();
  // A suspended context starts a new capture interval on resume.
  S.audioCtx.addEventListener('statechange', () => {
    if (S.audioCtx?.state !== 'running') resetAudioCaptureInterval();
  });
  const silentSink = S.audioCtx.createGain();
  silentSink.gain.value = 0;

  scriptNode.onaudioprocess = event => {
    const input = event.inputBuffer.getChannelData(0);
    let rms = 0;
    for (let index = 0; index < input.length; index++) rms += input[index] * input[index];
    rms = Math.sqrt(rms / input.length);
    S.lastAudioLevel = rms;
    if (S.prioritySpeechDraining || S.micOnlyActive) {
      if (pcmCapture.startMs !== null) resetAudioCaptureInterval();
      return;
    }
    if (S.prioritySpeechActive && rms >= S.silenceRmsThresholdValue) {
      S.prioritySpeechLastVoiceAt = Date.now();
      if (S.prioritySpeechFirstAudioPending) {
        S.prioritySpeechFirstAudioPending = false;
        S.tickAccum = S.TICK_MS;
      }
    }
    // Preserve silence duration so remote endpointing can observe the pause. The noise gate mutes samples instead of deleting time.
    const captured = pcmCapture.push(
      input, Date.now(), S.silenceDetectionEnabled && rms < S.silenceRmsThresholdValue,
      performance.now(),
    );
    if (captured.discontinuity) {
      discardBufferedAudio();
      S.audioCaptureEpoch += 1;
    }
    pushAudioChunk(captured.data, captured.endTs, captured.endMonotonicMs);
  };

  source.connect(gainNode);
  gainNode.connect(highpass);
  highpass.connect(compressor);
  compressor.connect(scriptNode);
  scriptNode.connect(silentSink);
  silentSink.connect(S.audioCtx.destination);
  S.captureAudioNodes = { source, gainNode, highpass, compressor, scriptNode, silentSink };
  S.micReady = true;
  return true;
}

export function stopAudioCapturePipeline() {
  resetAudioCaptureInterval();
  S.capturePcm = null;
  if (S.captureAudioNodes) {
    for (const node of Object.values(S.captureAudioNodes)) {
      try { node.disconnect(); } catch (_) {}
    }
    S.captureAudioNodes = null;
  }
  if (S.audioCtx) {
    S.audioCtx.close();
    S.audioCtx = null;
  }
  S.micReady = false;
}

export function setMicrophoneSensitivity(value) {
  const gain = Math.max(0.1, Math.min(3.0, Number(value) || 1.0));
  S.micSensitivityValue = gain;
  if (S.captureAudioNodes?.gainNode) S.captureAudioNodes.gainNode.gain.value = gain;
  return gain;
}
