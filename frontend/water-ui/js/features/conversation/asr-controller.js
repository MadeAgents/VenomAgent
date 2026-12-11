/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { safeText } from '../../core/text.js';
import { S } from '../../core/store.js';
import { notifyStateChanged } from '../../core/actions.js';
import { hideAsrCaption, showAsrCaption } from '../../ui/shared/asr-caption.js';

// The backend finalizes at 15 s and aborts by 18 s. This slightly longer
// watchdog only repairs presentation state when stop/abort is lost in transit.
export const ASR_LISTENING_WATCHDOG_MS = 20000;
export const ASR_FINALIZE_WATCHDOG_MS = 9000;

function syncMobileUi() {
  notifyStateChanged('asr-updated', ['conversation']);
}

function normalizeTranscript(value) {
  return safeText(value).replace(/\s+/g, ' ').trim();
}

function asrUtteranceId(payload = {}) {
  const explicit = String(payload.utterance_id || '').trim();
  if (explicit) return explicit;
  const sessionId = String(payload.session_id || S.SESSION_ID || 'default');
  const startTs = Number(payload.start_ts || 0);
  if (startTs > 0) return `${sessionId}:${startTs}`;
  if (S.activeAsr.utteranceId && !S.activeAsr.isFinal) return S.activeAsr.utteranceId;
  return `${sessionId}:asr-${Date.now()}`;
}

function rememberFinalAsr(utteranceId, transcript) {
  const normalized = normalizeTranscript(transcript);
  S.recentFinalAsr.push({ utteranceId, transcript: normalized, at: Date.now() });
  if (S.recentFinalAsr.length > 20) S.recentFinalAsr.shift();
}

export function hasRecentFinalAsr(transcript) {
  const normalized = normalizeTranscript(transcript);
  if (!normalized) return false;
  const cutoff = Date.now() - 15000;
  S.recentFinalAsr = S.recentFinalAsr.filter(item => item.at >= cutoff);
  return S.recentFinalAsr.some(item => item.transcript === normalized);
}

export function isCurrentAsrEvent(payload = {}) {
  const opened = S.activeAsr.phase !== 'idle' && S.activeAsr.phase !== 'final';
  if (!opened) return true;
  const incomingGeneration = payload.asr_generation;
  if (incomingGeneration !== undefined && Number(incomingGeneration) < Number(S.activeAsr.generation || 0)) return false;
  const id = String(payload.utterance_id || '');
  return !id || id === S.activeAsr.utteranceId;
}

export function handleAsrStarted(payload = {}) {
  const utteranceId = asrUtteranceId(payload);
  const currentOpen = S.activeAsr.phase !== 'idle' && S.activeAsr.phase !== 'final';
  if (currentOpen) {
    if ((S.activeAsr.phase === 'listening' || S.activeAsr.phase === 'partial')
        && !S.asrListeningTimer) {
      armListeningWatchdog(S.activeAsr.utteranceId, S.activeAsr.startedAt);
    }
    // Doubao may revise start_time while an utterance is still non-definite.
    // Keep one canonical open utterance instead of replacing it with every
    // provider offset revision.
    return;
  }
  const incomingStartTs = Number(payload.start_ts || 0);
  clearFinalizeWatchdog();
  const startedAt = Date.now();
  S.activeAsr = {
    utteranceId,
    text: '',
    phase: 'listening',
    isFinal: false,
    startedAt,
    startTs: incomingStartTs,
    generation: Number(payload.asr_generation || 0),
  };
  armListeningWatchdog(utteranceId, startedAt);
  // When priority speech is active the caption is driven by
  // refreshPrioritySpeechCaption in priority-speech-controller.js.
  if (!S.prioritySpeechActive && !S.prioritySpeechDraining) {
    showAsrCaption('listening', '正在聆听…');
  }
  syncMobileUi();
}

export function handleAsrStopped(payload = {}) {
  if (!isCurrentAsrEvent(payload)) return;
  if (S.activeAsr.phase === 'idle' || S.activeAsr.phase === 'final') return;
  const utteranceId = S.activeAsr.utteranceId || asrUtteranceId(payload);
  clearListeningWatchdog();
  if (payload.phase === 'aborted') {
    resetAsrState();
    return;
  }
  const text = S.activeAsr.text || '正在整理语音…';
  // When priority speech is active the caption is driven by
  // refreshPrioritySpeechCaption in priority-speech-controller.js.
  if (!S.prioritySpeechActive && !S.prioritySpeechDraining) {
    showAsrCaption('processing', text);
  }
  S.activeAsr = {
    ...S.activeAsr,
    utteranceId,
    phase: 'processing',
    isFinal: false,
    startedAt: 0,
  };
  clearFinalizeWatchdog();
  S.asrFinalizeTimer = setTimeout(() => {
    S.asrFinalizeTimer = null;
    if (S.activeAsr.utteranceId === utteranceId && !S.activeAsr.isFinal) {
      resetAsrState();
    }
  }, ASR_FINALIZE_WATCHDOG_MS);
  syncMobileUi();
}

function clearListeningWatchdog() {
  if (S.asrListeningTimer) clearTimeout(S.asrListeningTimer);
  S.asrListeningTimer = null;
}

function clearFinalizeWatchdog() {
  if (S.asrFinalizeTimer) clearTimeout(S.asrFinalizeTimer);
  S.asrFinalizeTimer = null;
}

function armListeningWatchdog(utteranceId, startedAt) {
  clearListeningWatchdog();
  const elapsed = Math.max(0, Date.now() - Number(startedAt || Date.now()));
  const remaining = Math.max(1, ASR_LISTENING_WATCHDOG_MS - elapsed);
  S.asrListeningTimer = setTimeout(() => {
    S.asrListeningTimer = null;
    const phase = S.activeAsr.phase;
    if (S.activeAsr.utteranceId === utteranceId
        && (phase === 'listening' || phase === 'partial')) {
      resetAsrState();
    }
  }, remaining);
}

export function resetAsrState() {
  clearListeningWatchdog();
  clearFinalizeWatchdog();
  const utteranceId = S.activeAsr.utteranceId || `asr-${Date.now()}`;
  S.activeAsr = {
    utteranceId,
    text: '',
    phase: 'idle',
    isFinal: true,
    startedAt: 0,
    startTs: 0,
  };
  hideAsrCaption();
  syncMobileUi();
}

export function handleRealtimeAsr(payload = {}) {
  if (!isCurrentAsrEvent(payload)) return;
  const transcript = normalizeTranscript(payload.transcript ?? payload.text ?? '');
  const isFinal = payload.is_final === true || payload.phase === 'final';
  const incomingUtteranceId = asrUtteranceId(payload);
  const incomingStartTs = Number(payload.start_ts || 0);
  if (!isFinal
      && S.activeAsr.phase === 'final'
      && incomingStartTs > 0
      && incomingStartTs <= Number(S.activeAsr.startTs || 0)) return;
  const hasOpenUtterance = S.activeAsr.phase !== 'idle'
    && S.activeAsr.phase !== 'final';
  // A provider final is authoritative for the single live microphone stream.
  // Preserve the canonical UI id even if Doubao revised its start offset.
  const utteranceId = hasOpenUtterance
    ? S.activeAsr.utteranceId
    : incomingUtteranceId;
  if (!isFinal && S.activeAsr.phase === 'processing') return;
  if (isFinal) {
    clearListeningWatchdog();
    clearFinalizeWatchdog();
  }
  if (isFinal && transcript && hasRecentFinalAsr(transcript)
      && S.activeAsr.utteranceId !== utteranceId) return;

  const startedAt = S.activeAsr.startedAt || Date.now();
  S.activeAsr = {
    utteranceId,
    text: transcript,
    phase: isFinal ? 'final' : 'partial',
    isFinal,
    startedAt: isFinal ? 0 : startedAt,
    startTs: Number(payload.start_ts || S.activeAsr.startTs || 0),
    generation: Number(payload.asr_generation ?? S.activeAsr.generation ?? 0),
  };
  if (!isFinal && !S.asrListeningTimer) {
    armListeningWatchdog(utteranceId, startedAt);
  }
  const displayText = transcript || (isFinal ? '未识别到有效语音' : '正在聆听…');
  // When priority speech is active the caption is driven by
  // refreshPrioritySpeechCaption in priority-speech-controller.js.
  if (!S.prioritySpeechActive && !S.prioritySpeechDraining) {
    showAsrCaption(isFinal ? 'final' : 'partial', displayText);
  }
  if (isFinal) rememberFinalAsr(utteranceId, transcript);
  syncMobileUi();
}
