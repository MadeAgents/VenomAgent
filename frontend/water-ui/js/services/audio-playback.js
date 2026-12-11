/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../core/store.js';
import { notifyStateChanged } from '../core/actions.js';
import {
  hideAgentReplyAfterPlayback,
  holdAgentReplyForPlayback,
} from '../ui/shared/dialogue-view.js';
import { sendWebSocketMessage } from './websocket-client.js';

function syncMobileUi() {
  notifyStateChanged('audio-playback', ['conversation']);
}

function sendAgentAudioStatus(action, text = '', playbackId = null) {
  sendWebSocketMessage({
    type: 'agent_audio_status',
    session_id: 'default',
    action,
    playback_id: playbackId || S.currentAgentAudioPlaybackId || String(S.audioPlaybackToken || 0),
    text,
    source_ts: Date.now(),
  });
}

export function enqueueAudioChunk(audioB64, text = '', playbackId = '', streaming = false) {
  if (!audioB64) return;
  if (streaming) {
    S.audioStreamId = playbackId;
    S.audioStreamEnded = false;
  }
  if (!S.audioPlaybackQueue) S.audioPlaybackQueue = [];
  S.audioPlaybackQueue.push({ audioB64, text, playbackId, streaming });
  S.streamingAudioActive = true;
  if (!S.audioPlaying) playNextAudioChunk();
}

function playNextAudioChunk() {
  if (!S.audioPlaybackQueue || S.audioPlaybackQueue.length === 0) {
    S.audioPlaying = false;
    if (S.audioStreamId && !S.audioStreamEnded) return;
    S.streamingAudioActive = false;
    notifyPlaybackEndedIfIdle('ended');
    return;
  }
  const delay = Math.max(0, (S.audioResumeNotBefore || 0) - performance.now());
  if (delay > 0) {
    S.audioPlaying = true;
    if (S.audioStartDelayTimer) clearTimeout(S.audioStartDelayTimer);
    S.audioStartDelayTimer = setTimeout(() => {
      S.audioStartDelayTimer = null;
      S.audioPlaying = false;
      playNextAudioChunk();
    }, delay);
    return;
  }
  S.audioPlaying = true;
  const next = S.audioPlaybackQueue.shift();
  playAudioBase64(
    next.audioB64, false,
    next.streaming ? null : playNextAudioChunk,
    next.text || '', next.playbackId || '', next.streaming,
    next.streaming ? playNextAudioChunk : null,
  );
}

export function endAudioStream(playbackId = '') {
  if (!playbackId || playbackId !== S.audioStreamId) return;
  S.audioStreamEnded = true;
  if (!S.audioPlaying && !(S.audioPlaybackQueue || []).length) {
    S.streamingAudioActive = false;
    notifyPlaybackEndedIfIdle('ended');
  }
}

export function stopAllPlayback({ hideDialogue = true } = {}) {
  const playbackId = S.currentAgentAudioPlaybackId || String(S.audioPlaybackToken || 0);
  const wasPlaying = S.agentAudioPlaying || S.audioPlaying || (S.activeAudioSources || []).length > 0;
  S.audioPlaybackToken = (S.audioPlaybackToken || 0) + 1;
  S.audioResumeNotBefore = performance.now() + (S.audioInterruptDelayMs || 250);
  if (S.audioStartDelayTimer) {
    clearTimeout(S.audioStartDelayTimer);
    S.audioStartDelayTimer = null;
  }
  S.audioPlaybackQueue = [];
  S.audioPlaying = false;
  S.streamingAudioActive = false;
  S.audioStreamId = '';
  S.audioStreamEnded = true;
  S.audioScheduledUntil = 0;
  for (const source of S.activeAudioSources || []) {
    try { source.stop(); } catch (_) {}
  }
  S.activeAudioSources = [];
  if (wasPlaying) sendAgentAudioStatus('stopped', '', playbackId);
  S.agentAudioPlaying = false;
  S.currentAgentAudioPlaybackId = '';
  if (hideDialogue) hideAgentReplyAfterPlayback();
  syncMobileUi();
}

export function playAudioBase64(
  b64, stopCurrent = false, onEnded = null, text = '', playbackId = '',
  streaming = false, onScheduled = null,
) {
  if (!b64) return;
  if (stopCurrent) stopAllPlayback({ hideDialogue: false });
  const delay = Math.max(0, (S.audioResumeNotBefore || 0) - performance.now());
  if (delay > 0) {
    if (S.audioStartDelayTimer) clearTimeout(S.audioStartDelayTimer);
    S.audioStartDelayTimer = setTimeout(() => {
      S.audioStartDelayTimer = null;
      playAudioBase64(b64, false, onEnded, text, playbackId, streaming, onScheduled);
    }, delay);
    return;
  }
  const playbackToken = S.audioPlaybackToken || 0;
  const bytes = base64ToBytes(b64);
  const wavBytes = isWavBytes(bytes) ? bytes : pcm16MonoToWav(bytes, 24000);
  const blob = new Blob([wavBytes], { type: 'audio/wav' });
  const url = URL.createObjectURL(blob);
  const context = ensurePlaybackContext();

  if (context && context.state !== 'closed') {
    const reader = new FileReader();
    reader.onload = () => {
      context.decodeAudioData(reader.result, (buffer) => {
        if (playbackToken !== (S.audioPlaybackToken || 0)) {
          URL.revokeObjectURL(url);
          return;
        }
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        const startAt = streaming
          ? Math.max(context.currentTime, S.audioScheduledUntil || 0)
          : 0;
        if (streaming) S.audioScheduledUntil = startAt + buffer.duration;
        const wrapper = { stop: () => { try { source.stop(); } catch (_) {} } };
        S.activeAudioSources.push(wrapper);
        source.onended = () => {
          URL.revokeObjectURL(url);
          S.activeAudioSources = S.activeAudioSources.filter(item => item !== wrapper);
          if (onEnded && playbackToken === (S.audioPlaybackToken || 0)) onEnded();
          else notifyPlaybackEndedIfIdle('ended', playbackToken);
        };
        source.start(startAt);
        markPlaybackStarted(playbackToken, text, playbackId);
        if (onScheduled) onScheduled();
      }, () => {
        if (playbackToken !== (S.audioPlaybackToken || 0)) {
          URL.revokeObjectURL(url);
          return;
        }
        playWithAudioElement(url, onEnded || (streaming ? playNextAudioChunk : null), text, playbackId);
      });
    };
    reader.readAsArrayBuffer(blob);
  } else {
    playWithAudioElement(url, onEnded || (streaming ? playNextAudioChunk : null), text, playbackId);
  }
}

export function unlockPlayback() {
  ensurePlaybackContext();
}

function ensurePlaybackContext() {
  if (!S.playbackCtx || S.playbackCtx.state === 'closed') {
    try {
      S.playbackCtx = new (window.AudioContext || window.webkitAudioContext)();
    } catch (_) {
      return null;
    }
  }
  if (S.playbackCtx.state === 'suspended') S.playbackCtx.resume().catch(() => {});
  return S.playbackCtx;
}

function playWithAudioElement(url, onEnded = null, text = '', playbackId = '') {
  const playbackToken = S.audioPlaybackToken || 0;
  const audio = new Audio(url);
  const wrapper = { stop: () => { audio.pause(); audio.src = ''; } };
  S.activeAudioSources.push(wrapper);
  audio.onended = () => {
    URL.revokeObjectURL(url);
    S.activeAudioSources = S.activeAudioSources.filter(item => item !== wrapper);
    if (onEnded && playbackToken === (S.audioPlaybackToken || 0)) onEnded();
    else notifyPlaybackEndedIfIdle('ended', playbackToken);
  };
  audio.onerror = audio.onended;
  audio.play().then(() => markPlaybackStarted(playbackToken, text, playbackId)).catch((error) => {
    console.warn('[audio] 播放被浏览器拦截:', error);
    audio.onended();
  });
}

function markPlaybackStarted(playbackToken, text = '', playbackId = '') {
  if (playbackToken !== (S.audioPlaybackToken || 0)) {
    return;
  }
  playbackId = playbackId || String(playbackToken);
  if (S.agentAudioPlaying && S.currentAgentAudioPlaybackId === playbackId) return;
  S.agentAudioPlaying = true;
  S.currentAgentAudioPlaybackId = playbackId;
  holdAgentReplyForPlayback();
  syncMobileUi();
  sendAgentAudioStatus('started', text, playbackId);
}

function notifyPlaybackEndedIfIdle(action = 'ended', playbackToken = S.audioPlaybackToken || 0) {
  if (playbackToken !== (S.audioPlaybackToken || 0)) return;
  if (S.audioStreamId && !S.audioStreamEnded) return;
  if ((S.activeAudioSources || []).length || (S.audioPlaybackQueue || []).length) return;
  if (!S.agentAudioPlaying) return;
  const playbackId = S.currentAgentAudioPlaybackId || String(playbackToken);
  S.agentAudioPlaying = false;
  S.currentAgentAudioPlaybackId = '';
  S.audioStreamId = '';
  S.audioScheduledUntil = 0;
  hideAgentReplyAfterPlayback();
  syncMobileUi();
  sendAgentAudioStatus(action, '', playbackId);
}

function base64ToBytes(b64) {
  const raw = atob(b64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function isWavBytes(bytes) {
  return bytes.length >= 12
    && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46
    && bytes[8] === 0x57 && bytes[9] === 0x41 && bytes[10] === 0x56 && bytes[11] === 0x45;
}

function pcm16MonoToWav(pcmBytes, sampleRate) {
  const wav = new Uint8Array(44 + pcmBytes.length);
  const view = new DataView(wav.buffer);
  writeAscii(wav, 0, 'RIFF');
  view.setUint32(4, 36 + pcmBytes.length, true);
  writeAscii(wav, 8, 'WAVE');
  writeAscii(wav, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(wav, 36, 'data');
  view.setUint32(40, pcmBytes.length, true);
  wav.set(pcmBytes, 44);
  return wav;
}

function writeAscii(bytes, offset, text) {
  for (let i = 0; i < text.length; i++) bytes[offset + i] = text.charCodeAt(i);
}
