/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';

export function renderConnectionState(kind) {
  if (D.wsDot) D.wsDot.className = `dot ${kind}`;
}

export function renderPackageCount() {
  if (D.pkgCount) D.pkgCount.textContent = S.sendCount;
}

export function resetPrioritySpeechView() {
  if (D.btnPrioritySpeech) {
    D.btnPrioritySpeech.classList.remove('active');
    D.btnPrioritySpeech.textContent = '按住说话';
  }
  if (D.btnMobilePrioritySpeech) {
    D.btnMobilePrioritySpeech.classList.remove('active');
    const label = D.btnMobilePrioritySpeech.querySelector('span:last-child');
    if (label) label.textContent = '按住说话';
  }
}
