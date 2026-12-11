/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */
import { S } from '../core/store.js';
import { stopAllPlayback, unlockPlayback } from './audio-playback.js';
import { sendWebSocketMessage } from './websocket-client.js';

export function syncBrowserTts() {
  sendWebSocketMessage({ type: 'browser_playback', enabled: S.browserPlaybackEnabled === true });
}

export function initBrowserTtsControl() {
  const control = document.getElementById('browserTtsEnabled');
  if (!control) return;
  control.checked = S.browserPlaybackEnabled === true;
  control.addEventListener('change', () => {
    S.browserPlaybackEnabled = control.checked;
    if (control.checked) unlockPlayback();
    else stopAllPlayback({ hideDialogue: false });
    syncBrowserTts();
  });
}
