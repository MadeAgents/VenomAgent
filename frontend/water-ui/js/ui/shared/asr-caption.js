/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';

export function showAsrCaption(phase, text) {
  if (!D.asrBubble || !D.asrKind || !D.asrText) return;
  const labels = {
    listening: 'Listening',
    partial: 'You',
    processing: 'Recognizing',
    final: 'You',
    notice: 'ASR',
  };
  const fallback = phase === 'listening'
    ? '正在聆听…'
    : phase === 'processing' ? '正在整理语音…' : '未识别到有效语音';
  D.asrKind.textContent = labels[phase] || 'You';
  D.asrText.textContent = text || fallback;
  D.asrBubble.className = `asr-bubble visible ${phase}`;
  D.asrBubble.setAttribute('aria-hidden', 'false');
  if (S.asrHideTimer) clearTimeout(S.asrHideTimer);
  S.asrHideTimer = null;
  if (phase === 'final' || phase === 'notice') {
    S.asrHideTimer = setTimeout(() => {
      D.asrBubble.classList.remove('visible');
      D.asrBubble.setAttribute('aria-hidden', 'true');
      S.asrHideTimer = null;
    }, 6000);
  }
}

export function hideAsrCaption() {
  if (S.asrHideTimer) clearTimeout(S.asrHideTimer);
  S.asrHideTimer = null;
  if (!D.asrBubble) return;
  D.asrBubble.classList.remove('visible');
  D.asrBubble.setAttribute('aria-hidden', 'true');
}
