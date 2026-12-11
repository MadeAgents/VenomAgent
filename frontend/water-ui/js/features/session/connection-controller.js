/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { notifyStateChanged, resetMediaUplinkState } from '../../core/actions.js';
import { S } from '../../core/store.js';
import { syncBrowserTts } from '../../services/browser-tts.js';
import { connectWebSocket } from '../../services/websocket-client.js';
import { normalizeDeviceOutput } from '../../services/device-client.js';
import { routeServerEvent, reportServerEventError } from '../conversation/server-event-router.js';
import { resetAsrState } from '../conversation/asr-controller.js';
import { resetPrioritySpeechState } from '../conversation/priority-speech-controller.js';
import {
  renderConnectionState,
  resetPrioritySpeechView,
} from '../../ui/shared/connection-view.js';

function resetPrioritySpeech() {
  resetPrioritySpeechState();
  resetPrioritySpeechView();
}

export function connectAgentSocket() {
  connectWebSocket({
    onOpen: socket => {
      S.ws = socket;
      S.wsReady = true;
      syncBrowserTts();
      resetMediaUplinkState('websocket-open');
      S.wsCongestedSince = 0;
      S.mediaBackpressurePaused = false;
      renderConnectionState('on');
      notifyStateChanged('websocket-open', ['connection']);
    },
    onClose: () => {
      S.ws = null;
      S.wsReady = false;
      resetMediaUplinkState('websocket-close');
      S.wsCongestedSince = 0;
      S.mediaBackpressurePaused = false;
      renderConnectionState('off');
      resetPrioritySpeech();
      resetAsrState();
      notifyStateChanged('websocket-close', ['connection', 'media']);
    },
    onError: () => {
      renderConnectionState('warn');
      notifyStateChanged('websocket-error', ['connection']);
    },
    onMessage: data => {
      try {
        for (const message of normalizeDeviceOutput(JSON.parse(data))) routeServerEvent(message);
      } catch (error) {
        reportServerEventError(error);
      }
    },
  });
}
