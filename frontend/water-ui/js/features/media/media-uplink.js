/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { commitDrainedAudio } from '../../services/audio-capture-service.js';
import {
  getWebSocket,
  getWebSocketBufferedAmount,
  checkWebSocketWriteTimeout,
  isWebSocketOpen,
  sendWebSocketBinary,
  sendWebSocketMessage,
} from '../../services/websocket-client.js';
import { renderConnectionState, renderPackageCount } from '../../ui/shared/connection-view.js';
import {
  startWebCodecsCapture,
  webcodecsCameraSupported,
} from './webcodecs-camera.js';
import { VideoUplinkWindow, videoPacketFits } from './video-uplink-window.js';

const WS_SOFT_BUFFER_BYTES = 256 * 1024;
const WS_HARD_BUFFER_BYTES = 2 * 1024 * 1024;
const MEDIA_CAPTURE_TIMEOUT_MS = 500;
const MAX_PARALLEL_CAPTURES = 2;
const VIDEO_FRAME_JPEG = 0x01;
const VIDEO_PROBE_INTERVAL_MS = 10000;
const VIDEO_PROBE_TIMEOUT_MS = 30000;
let videoProbeSequence = 0;
let lastVideoProbeAt = 0;
const pendingVideoProbes = new Map();
const videoWindow = new VideoUplinkWindow();
let videoWindowSocket = null;
let videoRecoveryProbeId = null;
let lastVideoRecoveryProbeAt = -Infinity;

function videoWindowReady() {
  const socket = getWebSocket();
  if (socket !== videoWindowSocket) {
    videoWindowSocket = socket;
    videoWindow.reset();
    videoRecoveryProbeId = null;
    lastVideoRecoveryProbeAt = -Infinity;
    pendingVideoProbes.clear();
  }
  if (!isWebSocketOpen()) return false;
  const now = performance.now();
  if (videoWindow.timedOut(now)) {
    // Video cannot tear down the shared audio/control connection. A small
    // ordered probe recovers lost receipts without sending more JPEGs.
    if (now - lastVideoRecoveryProbeAt >= 5000) {
      if (videoRecoveryProbeId) pendingVideoProbes.delete(videoRecoveryProbeId);
      videoRecoveryProbeId = sendVideoProbe(0, {
        recoveryIds: [...videoWindow.pending.keys()],
      });
      lastVideoRecoveryProbeAt = now;
    }
    return false;
  }
  return videoWindow.canSend();
}

function shouldEncodeVideo() {
  return videoWindowReady() && getWebSocketBufferedAmount() < WS_SOFT_BUFFER_BYTES;
}

let webcodecsController = null;

function sendVideoProbe(sourceTs = 0, { flowControl = false, recoveryIds = null } = {}) {
  const probeId = `video-${++videoProbeSequence}`;
  const sentAt = performance.now();
  const payload = { type: 'latency_probe', probe_id: probeId, media_kind: 'video', source_ts: sourceTs };
  if (sendWebSocketMessage(payload)) {
    pendingVideoProbes.set(probeId, { sentAt, flowControl, recoveryIds });
    if (flowControl) videoWindow.sent(probeId, sentAt);
    return probeId;
  }
  return null;
}

export function handleVideoProbeAck(message) {
  const probe = pendingVideoProbes.get(String(message.probe_id || ''));
  if (!probe) return;
  pendingVideoProbes.delete(String(message.probe_id));
  if (probe.recoveryIds) {
    // A probe ACK proves earlier packets were consumed. Only release the
    // captured IDs: a late recovery ACK must not release newer frames.
    for (const id of probe.recoveryIds) {
      videoWindow.acknowledge(id);
      pendingVideoProbes.delete(id);
    }
    if (videoRecoveryProbeId === String(message.probe_id)) videoRecoveryProbeId = null;
    return;
  }
  if (probe.flowControl) {
    // media_match may be false when ingress already replaced an old frame.
    // The ordered receipt still means its bytes have left the network.
    videoWindow.acknowledge(String(message.probe_id));
  }
}

function expireVideoProbes(now) {
  if (now - lastVideoProbeAt < VIDEO_PROBE_INTERVAL_MS) return;
  lastVideoProbeAt = now;
  const expiredBefore = performance.now() - VIDEO_PROBE_TIMEOUT_MS;
  for (const [id, probe] of pendingVideoProbes) {
    if (probe.sentAt < expiredBefore) {
      pendingVideoProbes.delete(id);
    }
  }
}

function encodeVideoFramePacket(sourceTs, bytes) {
  const jpeg = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const packet = new Uint8Array(9 + jpeg.byteLength);
  packet[0] = VIDEO_FRAME_JPEG;
  // Epoch milliseconds are below Number.MAX_SAFE_INTEGER. Split the uint64
  // into two uint32 words to work in runtimes and static analyzers without
  // BigInt support while preserving the existing big-endian wire format.
  const timestamp = Math.max(0, Math.floor(Number(sourceTs) || 0));
  const view = new DataView(packet.buffer);
  view.setUint32(1, Math.floor(timestamp / 0x100000000), false);
  view.setUint32(5, timestamp % 0x100000000, false);
  packet.set(jpeg, 9);
  return packet;
}

function handleWebcodecsFrame(bytes, sourceTs) {
  const now = Date.now();
  const bufferedBytes = getWebSocketBufferedAmount();
  if (now - sourceTs >= MEDIA_CAPTURE_TIMEOUT_MS) return;
  if (!videoWindowReady() || !videoPacketFits(bufferedBytes, Number(bytes?.byteLength || 0))) return;
  if (!bytes || bytes.byteLength === 0 || !isWebSocketOpen()) return;
  if (sendWebSocketBinary(encodeVideoFramePacket(sourceTs, bytes))) {
    sendVideoProbe(sourceTs, { flowControl: true });
    expireVideoProbes(now);
  }
}

export function startVideoFramePipeline(track) {
  if (!track || !webcodecsCameraSupported()) {
    S.videoUsesWebCodecs = false;
    return false;
  }
  const controller = startWebCodecsCapture(track, handleWebcodecsFrame, shouldEncodeVideo);
  if (!controller) {
    S.videoUsesWebCodecs = false;
    return false;
  }
  webcodecsController = controller;
  S.videoUsesWebCodecs = true;
  return true;
}

export function stopVideoFramePipeline() {
  if (webcodecsController) {
    webcodecsController.close();
    webcodecsController = null;
  }
  S.videoUsesWebCodecs = false;
  pendingVideoProbes.clear();
  videoWindow.reset();
  videoWindowSocket = null;
  videoRecoveryProbeId = null;
  lastVideoRecoveryProbeAt = -Infinity;
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let index = 0; index < bytes.byteLength; index++) {
    binary += String.fromCharCode(bytes[index]);
  }
  return btoa(binary);
}

function mediaBackpressure(now) {
  const bufferedAmount = getWebSocketBufferedAmount();
  if (bufferedAmount > WS_HARD_BUFFER_BYTES) {
    if (!S.wsCongestedSince) S.wsCongestedSince = now;
  } else {
    S.wsCongestedSince = 0;
  }
  const paused = bufferedAmount >= WS_HARD_BUFFER_BYTES;
  if (paused !== S.mediaBackpressurePaused) {
    S.mediaBackpressurePaused = paused;
    renderConnectionState(paused ? 'warn' : 'on');
  }
  return {
    bufferedAmount,
    dropImage: bufferedAmount > WS_SOFT_BUFFER_BYTES,
    paused,
  };
}

function takePendingFrame(dropImage) {
  if (dropImage) {
    S.mediaPendingFrame = null;
    S.mediaPendingFrameSourceTs = 0;
    return { frame: null, sourceTs: 0 };
  }
  const pending = {
    frame: S.mediaPendingFrame,
    sourceTs: Number(S.mediaPendingFrameSourceTs || 0),
  };
  S.mediaPendingFrame = null;
  S.mediaPendingFrameSourceTs = 0;
  return pending;
}

function scheduleFrameCapture(captureFrame, now, pressure) {
  if (!S.capturing || pressure.dropImage || pressure.paused) return;
  if (Number(S.mediaCaptureInFlight || 0) >= MAX_PARALLEL_CAPTURES) return;

  const token = Number(S.mediaCaptureToken || 0);
  S.mediaCaptureInFlight = Number(S.mediaCaptureInFlight || 0) + 1;
  S.mediaSendInFlight = true;
  if (!S.mediaCaptureStartedAt) S.mediaCaptureStartedAt = now;

  let timedOut = false;
  const timeoutId = setTimeout(() => {
    if (token !== S.mediaCaptureToken) return;
    timedOut = true;
  }, MEDIA_CAPTURE_TIMEOUT_MS);
  const capture = Promise.resolve().then(() => captureFrame());
  capture
    .then(frame => {
      if (token !== S.mediaCaptureToken || !S.capturing || !frame) return;
      const durationMs = Math.max(0, Date.now() - now);
      if (
        timedOut
        || durationMs >= MEDIA_CAPTURE_TIMEOUT_MS
        || now <= Number(S.mediaLastAcceptedFrameSourceTs || 0)
      ) {
        return;
      }
      S.mediaPendingFrame = frame;
      S.mediaPendingFrameSourceTs = now;
      S.mediaLastAcceptedFrameSourceTs = now;
    })
    .catch(error => {
      if (token !== S.mediaCaptureToken) return;
      console.warn('[media] image capture failed:', error);
    })
    .finally(() => {
      clearTimeout(timeoutId);
      if (token !== S.mediaCaptureToken) return;
      S.mediaCaptureInFlight = Math.max(0, Number(S.mediaCaptureInFlight || 0) - 1);
      S.mediaSendInFlight = S.mediaCaptureInFlight > 0;
      if (!S.mediaSendInFlight) S.mediaCaptureStartedAt = 0;
    });
}

export function sendMediaPackage(force, drainAudio, captureFrame) {
  if (!S.wsReady || !isWebSocketOpen()) return;
  if (checkWebSocketWriteTimeout()) return;
  if (!S.capturing && !force) return;

  const now = Date.now();
  const pressure = mediaBackpressure(now);
  if (pressure.paused) {
    // Keep PCM in its existing 500ms cache; video yields first. The socket
    // watchdog independently replaces a write that makes no progress.
    return;
  }
  const webcodecsActive = S.videoUsesWebCodecs === true;
  const audioDue = force
    || now - Number(S.lastAudioSendAt || 0) >= Number(S.AUDIO_TICK_MS || 80);
  const audioBuffer = (audioDue && S.audioSource === 'browser' && !S.micOnlyActive)
    ? drainAudio(false)
    : new ArrayBuffer(0);
  const pendingInteractions = S.interactionQueue.splice(0);
  // A phone mounted on the robot moves with the chassis.  Those accelerometer
  // readings are robot motion, not a user shaking the browser avatar.
  const interactions = S.embodimentIdentity === 'robot-mobile'
    ? pendingInteractions.filter(item => item?.gesture !== 'sway' && item?.gesture !== 'burst')
    : pendingInteractions;
  const pending = webcodecsActive
    ? { frame: null, sourceTs: 0 }
    : takePendingFrame(pressure.dropImage || pressure.paused);
  let frame = pending.frame;
  if (frame !== null && pressure.bufferedAmount + frame.length > WS_SOFT_BUFFER_BYTES) {
    frame = null;
  }

  if (audioBuffer.byteLength > 0 || frame !== null || interactions.length > 0) {
    const sent = sendWebSocketMessage({
      session_id: 'default',
      source_ts: now,
      audio_source_ts: audioBuffer.byteLength > 0 ? Number(S.drainedAudioEndTs || now) : 0,
      audio_capture_epoch: Number(S.audioCaptureEpoch || 0),
      audio_sequence: audioBuffer.byteLength > 0 ? Number(S.audioCaptureSequence || 0) + 1 : 0,
      audio_capture_age_ms: Number(S.drainedAudioCaptureAgeMs || 0),
      image_source_ts: frame !== null ? pending.sourceTs : 0,
      tick_ms: S.TICK_MS,
      image: frame,
      audio: audioBuffer.byteLength > 0 ? arrayBufferToBase64(audioBuffer) : '',
      audio_sample_rate: 16000,
      has_audio: audioBuffer.byteLength > 0,
      has_image: frame !== null,
      silence_detection_enabled: S.silenceDetectionEnabled,
      silence_rms_threshold: S.silenceRmsThresholdValue,
      interactions,
      device_state: {
        orientation: screen.orientation?.type || 'unknown',
        gyro: (S.gyroEnabled && S.embodimentIdentity !== 'robot-mobile') ? {
          beta: +S.gyroBeta.toFixed(1),
          gamma: +S.gyroGamma.toFixed(1),
          alpha: +S.gyroAlpha.toFixed(1),
        } : null,
        movement: null,
        is_mobile: S.isMobile,
        has_touch: S.hasTouch,
      },
      location: S.lastLocation,
    });
    if (sent) {
      if (audioBuffer.byteLength > 0) {
        commitDrainedAudio();
        S.audioCaptureSequence += 1;
      }
      if (audioDue) S.lastAudioSendAt = now;
      S.sendCount += 1;
      renderPackageCount();
    } else {
      S.interactionQueue.unshift(...pendingInteractions);
    }
  }

  if (!webcodecsActive) scheduleFrameCapture(captureFrame, now, pressure);
}

export function sendMediaPackageImmediately(drainAudio, captureFrame) {
  S.tickAccum = 0;
  sendMediaPackage(true, drainAudio, captureFrame);
}
