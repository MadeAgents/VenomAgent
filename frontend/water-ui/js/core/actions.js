/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S, store } from './store.js';
import { APP_EVENT, emitAppEvent } from './app-events.js';

export function notifyStateChanged(reason, slices = []) {
  emitAppEvent(APP_EVENT.STATE_CHANGED, { reason, slices });
}

export function patchState(sliceName, patch, reason = sliceName) {
  const slice = store[sliceName];
  if (!slice) throw new Error(`Unknown state slice: ${sliceName}`);
  Object.assign(slice, patch);
  notifyStateChanged(reason, [sliceName]);
  return slice;
}

export function setConnectionState(patch, reason = 'connection') {
  return patchState('connection', patch, reason);
}

export function setSessionState(patch, reason = 'session') {
  return patchState('session', patch, reason);
}

export function setMediaState(patch, reason = 'media') {
  return patchState('media', patch, reason);
}

export function resetMediaUplinkState(reason = 'media-uplink-reset') {
  S.mediaCaptureToken = Number(S.mediaCaptureToken || 0) + 1;
  Object.assign(store.connection, {
    mediaSendInFlight: false,
    mediaCaptureInFlight: 0,
    mediaCaptureStartedAt: 0,
    mediaCaptureRetryNotBefore: 0,
    mediaPendingFrame: null,
    mediaPendingFrameSourceTs: 0,
    mediaLastAcceptedFrameSourceTs: 0,
  });
  notifyStateChanged(reason, ['connection']);
}
