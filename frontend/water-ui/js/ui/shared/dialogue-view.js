/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';

export function showAgentReply(text) {
  D.dialogueBubble.classList.remove('silent');
  D.dialogueBubble.classList.add('speak');
  if (D.dialogueKind) D.dialogueKind.textContent = 'Speak';
  D.replyTextEl.textContent = text;
  D.replyTextEl.style.animation = 'none';
  D.replyTextEl.offsetHeight;
  D.replyTextEl.style.animation = 'fadeInText 0.3s ease forwards';
  D.cursorBlink.style.display = 'inline-block';
  D.dialogueBubble.classList.add('visible');
  if (S.dialogueTimer) clearTimeout(S.dialogueTimer);
  S.dialogueTimer = setTimeout(() => {
    D.dialogueBubble.classList.remove('visible');
    D.cursorBlink.style.display = 'none';
    S.dialogueTimer = null;
  }, Math.max(3000, Math.min(9000, text.length * 180)));
}

export function holdAgentReplyForPlayback() {
  if (!D.dialogueBubble.classList.contains('speak')) return;
  if (S.dialogueTimer) clearTimeout(S.dialogueTimer);
  S.dialogueTimer = null;
  D.dialogueBubble.classList.add('visible');
}

export function hideAgentReplyAfterPlayback() {
  if (!D.dialogueBubble.classList.contains('speak')) return;
  if (S.dialogueTimer) clearTimeout(S.dialogueTimer);
  S.dialogueTimer = null;
  D.dialogueBubble.classList.remove('visible');
  D.cursorBlink.style.display = 'none';
}

export function showSilent(activity = {}) {
  const reason = String(activity.reason || '');
  let text = '保持沉默';
  if (reason === 'model_mission_create') text = '已创建跟踪事项，保持沉默';
  else if (['model_mission_update', 'model_mission_manage'].includes(reason)) text = '已更新跟踪事项，保持沉默';
  else if (activity.suppressed) text = '当前未播报';

  D.dialogueBubble.classList.remove('speak');
  D.dialogueBubble.classList.add('silent');
  if (D.dialogueKind) D.dialogueKind.textContent = 'Silent';
  D.replyTextEl.textContent = text;
  D.cursorBlink.style.display = 'none';
  D.dialogueBubble.classList.add('visible');
  if (S.dialogueTimer) clearTimeout(S.dialogueTimer);
  S.dialogueTimer = setTimeout(() => {
    D.dialogueBubble.classList.remove('visible');
    S.dialogueTimer = null;
  }, 3000);
}
