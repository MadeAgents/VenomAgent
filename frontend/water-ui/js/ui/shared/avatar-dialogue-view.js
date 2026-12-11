/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';

export function getReplyForState(type) {
  const replies = S.replies[type] || S.replies.click;
  return replies[Math.floor(Math.random() * replies.length)];
}

export function showAvatarDialogue(text) {
  D.dialogueBubble.classList.remove('silent');
  D.dialogueBubble.classList.add('speak');
  if (D.dialogueKind) D.dialogueKind.textContent = '';
  D.replyTextEl.textContent = text;
  D.replyTextEl.style.animation = 'none';
  D.replyTextEl.offsetHeight;
  D.replyTextEl.style.animation = 'fadeInText 0.3s ease forwards';
  D.cursorBlink.style.display = 'inline-block';
  D.dialogueBubble.classList.add('visible');
  if (S.dialogueTimer) clearTimeout(S.dialogueTimer);
  S.dialogueTimer = setTimeout(hideAvatarDialogue, 2500);
}

export function hideAvatarDialogue() {
  D.dialogueBubble.classList.remove('visible');
  D.cursorBlink.style.display = 'none';
  if (S.dialogueTimer) clearTimeout(S.dialogueTimer);
  S.dialogueTimer = null;
}
