/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

import { D } from '../dom-registry.js';

export function initMobileThinking() {
  const toggle = () => {
    const expanded = D.reasoningBubble.classList.toggle('expanded');
    D.reasoningBubble.setAttribute('aria-expanded', String(expanded));
  };
  D.reasoningBubble?.addEventListener('click', toggle);
  D.reasoningBubble?.addEventListener('keydown', event => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      toggle();
    }
  });
}
