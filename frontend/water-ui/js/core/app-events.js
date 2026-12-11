/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

export const APP_EVENT = Object.freeze({
  STATE_CHANGED: 'state:changed',
  AVATAR_DEFAULT_VOICE_SYNC: 'avatar:default-voice-sync',
});

const listeners = new Map();

export function onAppEvent(type, listener) {
  if (!listeners.has(type)) listeners.set(type, new Set());
  listeners.get(type).add(listener);
  return () => listeners.get(type)?.delete(listener);
}

export function emitAppEvent(type, detail = {}) {
  for (const listener of listeners.get(type) || []) {
    try {
      listener(detail);
    } catch (error) {
      console.error(`[app-event] ${type} listener failed:`, error);
    }
  }
}
