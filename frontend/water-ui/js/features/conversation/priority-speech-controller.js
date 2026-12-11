/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { sendWebSocketMessage } from '../../services/websocket-client.js';
import { D } from '../../ui/dom-registry.js';

const PERCEPTION_SESSION_ID = 'default';

export function sendPrioritySpeech(action, captureId, { expectFinal = true } = {}) {
  return sendWebSocketMessage({
    type: 'priority_speech',
    action,
    capture_id: captureId,
    session_id: PERCEPTION_SESSION_ID,
    source_ts: Date.now(),
    expect_final: expectFinal,
  });
}

function clearEndTimer() {
  if (S.prioritySpeechEndTimer !== null) clearTimeout(S.prioritySpeechEndTimer);
  S.prioritySpeechEndTimer = null;
}

function finishPrioritySpeech({ expectFinal = false } = {}) {
  const captureId = S.prioritySpeechCaptureId;
  if (!captureId) return false;
  clearEndTimer();
  const sent = sendPrioritySpeech('end', captureId, { expectFinal });
  S.prioritySpeechDraining = false;
  S.prioritySpeechCaptureId = '';
  S.prioritySpeechHasFinal = false;
  S.prioritySpeechOpenUtterance = false;
  S.prioritySpeechFirstAudioPending = false;
  S.prioritySpeechLastVoiceAt = 0;
  S.prioritySpeechLastFinalAt = 0;
  S.prioritySpeechAccumulatedText = '';
  return sent;
}

function refreshPrioritySpeechCaption() {
  if (!D.asrBubble || !D.asrKind || !D.asrText) return;
  const text = S.prioritySpeechAccumulatedText;
  const open = S.prioritySpeechOpenUtterance;
  // Cancel the 6 s auto-hide timer managed by showAsrCaption for 'final'.
  if (S.asrHideTimer) { clearTimeout(S.asrHideTimer); S.asrHideTimer = null; }

  let html = '';
  if (text) {
    // Each recognised final on its own line.
    html += text.split('\n').map(line => `<span class="asr-line">${line}</span>`).join('');
  }
  if (text && open) {
    html += '<span class="asr-hint">正在聆听…</span>';
  } else if (!text && open) {
    html = '<span class="asr-hint">正在聆听…</span>';
  } else if (!text && !open) {
    html = '<span class="asr-hint">请讲话…</span>';
  }
  // else: text && !open — only the recognised lines, no hint (user can release).

  D.asrKind.textContent = text ? 'You' : 'Listening';
  D.asrText.innerHTML = html;
  D.asrBubble.className = 'asr-bubble visible partial';
  D.asrBubble.setAttribute('aria-hidden', 'false');
}

export function beginPrioritySpeech(captureId) {
  if (S.prioritySpeechActive || S.prioritySpeechDraining) return false;
  if (!sendPrioritySpeech('start', captureId)) return false;
  clearEndTimer();
  S.prioritySpeechActive = true;
  S.prioritySpeechDraining = false;
  S.prioritySpeechCaptureId = captureId;
  S.prioritySpeechHasFinal = false;
  S.prioritySpeechOpenUtterance = false;
  S.prioritySpeechFirstAudioPending = true;
  S.prioritySpeechLastVoiceAt = 0;
  S.prioritySpeechLastFinalAt = 0;
  S.prioritySpeechAccumulatedText = '';
  return true;
}

export function releasePrioritySpeech(flushAudio) {
  if (!S.prioritySpeechActive) return false;
  S.prioritySpeechActive = false;
  S.prioritySpeechDraining = true;
  flushAudio?.();
  // Only wait for a final that has already registered a speech_start.
  // If no voice was ever detected there is nothing to wait for.
  if (!S.prioritySpeechLastVoiceAt) {
    finishPrioritySpeech({ expectFinal: false });
    return true;
  }
  if (S.prioritySpeechOpenUtterance) {
    // An utterance is still being processed by ASR — tell the backend to
    // wait for its final.
    finishPrioritySpeech({ expectFinal: true });
    return true;
  }
  // Recognition is complete (finals received, no open utterance).
  finishPrioritySpeech({ expectFinal: false });
  return true;
}

export function observePrioritySpeechAsr(payload = {}) {
  const captureId = String(payload.capture_id || '');
  if (!captureId || captureId !== S.prioritySpeechCaptureId) return;
  const phase = String(payload.phase || '');
  if (phase === 'aborted') {
    S.prioritySpeechOpenUtterance = false;
    S.prioritySpeechFirstAudioPending = true;
    if (S.prioritySpeechDraining) finishPrioritySpeech({ expectFinal: false });
    return;
  }
  if (phase === 'listening' || phase === 'partial') {
    S.prioritySpeechOpenUtterance = true;
    refreshPrioritySpeechCaption();
  }
  if (payload.is_final === true || phase === 'final') {
    S.prioritySpeechHasFinal = true;
    S.prioritySpeechOpenUtterance = false;
    S.prioritySpeechLastFinalAt = Date.now();
    const text = String(payload.transcript || '').trim();
    if (text) {
      S.prioritySpeechAccumulatedText = S.prioritySpeechAccumulatedText
        ? `${S.prioritySpeechAccumulatedText}\n${text}`
        : text;
    }
    refreshPrioritySpeechCaption();
    if (S.prioritySpeechDraining) finishPrioritySpeech({ expectFinal: false });
  }
}

export function resetPrioritySpeechState() {
  clearEndTimer();
  S.prioritySpeechActive = false;
  S.prioritySpeechDraining = false;
  S.prioritySpeechCaptureId = '';
  S.prioritySpeechHasFinal = false;
  S.prioritySpeechOpenUtterance = false;
  S.prioritySpeechFirstAudioPending = false;
  S.prioritySpeechLastVoiceAt = 0;
  S.prioritySpeechLastFinalAt = 0;
  S.prioritySpeechAccumulatedText = '';
}
