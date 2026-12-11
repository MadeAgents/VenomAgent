/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

let reconnectTimer = null;
import { browserMediaHello, connectBrowserDevice } from './device-client.js';
let socket = null;
let mediaReady = false;
let activeHandlers = {};
let writeWatchdog = null;
let enqueuedBytes = 0;
let drainedBytes = 0;
let lastWriteProgressAt = 0;
const textEncoder = new TextEncoder();
const WRITE_TIMEOUT_MS = 5000;

function scheduleReconnect(closedSocket, event) {
  if (closedSocket !== socket) return;
  if (writeWatchdog) clearInterval(writeWatchdog);
  writeWatchdog = null;
  socket = null;
  mediaReady = false;
  reconnectTimer = setTimeout(() => connectWebSocket(activeHandlers), 2000);
  activeHandlers.onClose?.(event);
}

function replaceStalledSocket(reason) {
  const stalled = socket;
  try {
    stalled.close(4000, reason);
  } finally {
    // close() can wait for queued writes. Recovery must not wait for onclose.
    scheduleReconnect(stalled, {currentTarget: stalled, code: 4000, reason, wasClean: false});
  }
}

function sampleWriteProgress(now = performance.now()) {
  const buffered = getWebSocketBufferedAmount();
  const drained = Math.max(0, enqueuedBytes - buffered);
  if (buffered === 0 || drained > drainedBytes) lastWriteProgressAt = now;
  drainedBytes = Math.max(drainedBytes, drained);
  return buffered;
}

export function checkWebSocketWriteTimeout(now = performance.now()) {
  if (!isWebSocketOpen()) return false;
  if (sampleWriteProgress(now) > 0 && now - lastWriteProgressAt >= WRITE_TIMEOUT_MS) {
    replaceStalledSocket('media_send_timeout');
    return true;
  }
  return false;
}

function sendPayload(payload, byteLength) {
  if (!isWebSocketOpen()) return false;
  sampleWriteProgress();
  try {
    socket.send(payload);
    enqueuedBytes += byteLength;
    return true;
  } catch (error) {
    replaceStalledSocket('media_send_failed');
    return false;
  }
}

export function connectWebSocket(handlers = {}) {
  activeHandlers = handlers;
  if (socket && (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING)) {
    return;
  }
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const path = location.pathname.startsWith('/agent-debug/')
    ? '/agent-debug/ws'
    : '/ws';
  const nextSocket = new WebSocket(`${protocol}//${location.host}${path}`);
  socket = nextSocket;
  nextSocket.onopen = async () => {
    if (nextSocket !== socket) return;
    try {
      await connectBrowserDevice();
    } catch (error) {
      activeHandlers.onError?.(error);
      nextSocket.close(4001, 'device_registration_failed');
      return;
    }
    if (nextSocket !== socket || nextSocket.readyState !== WebSocket.OPEN) return;
    enqueuedBytes = 0;
    drainedBytes = 0;
    lastWriteProgressAt = performance.now();
    if (writeWatchdog) clearInterval(writeWatchdog);
    writeWatchdog = setInterval(checkWebSocketWriteTimeout, 250);
    nextSocket.send(JSON.stringify(browserMediaHello()));
    mediaReady = true;
    activeHandlers.onOpen?.(nextSocket);
  };
  nextSocket.onclose = event => {
    scheduleReconnect(nextSocket, event);
  };
  nextSocket.onerror = event => {
    if (nextSocket === socket) activeHandlers.onError?.(event);
  };
  nextSocket.onmessage = event => {
    if (nextSocket === socket) activeHandlers.onMessage?.(event.data);
  };
}

export function sendWebSocketMessage(payload) {
  const serialized = typeof payload === 'string' ? payload : JSON.stringify(payload);
  return sendPayload(serialized, textEncoder.encode(serialized).byteLength);
}

export function sendWebSocketBinary(payload) {
  return sendPayload(payload, Number(payload.byteLength ?? payload.size ?? 0));
}

export function getWebSocket() {
  return socket;
}

export function getWebSocketBufferedAmount() {
  return Number(socket?.bufferedAmount || 0);
}

export function isWebSocketOpen() {
  return Boolean(mediaReady && socket && socket.readyState === WebSocket.OPEN);
}
