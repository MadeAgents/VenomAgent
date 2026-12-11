/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';

export function showReasoning(text) {
  if (!text || !D.reasoningTextEl || !D.reasoningBubble) return;
  D.reasoningTextEl.textContent = text;
  D.reasoningBubble.classList.add('visible');
  D.reasoningBubble.style.opacity = '1';
  D.reasoningBubble.style.transform = 'translateY(0)';
  if (S.reasoningTimer) clearTimeout(S.reasoningTimer);
  S.reasoningTimer = setTimeout(() => {
    D.reasoningBubble.classList.remove('visible', 'expanded');
    D.reasoningBubble.setAttribute('aria-expanded', 'false');
    D.reasoningBubble.style.opacity = '0';
    D.reasoningBubble.style.transform = 'translateY(-6px)';
    S.reasoningTimer = null;
  }, Math.max(3000, Math.min(8000, text.length * 200)));
}
