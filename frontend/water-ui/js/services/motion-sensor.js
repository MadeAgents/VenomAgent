/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../core/store.js';
import { isWebSocketOpen, sendWebSocketMessage } from './websocket-client.js';

let motionHandler = null;
let listenersStarted = false;
let imuSeq = 0;
let lastImuSendMs = 0;
const IMU_MIN_INTERVAL_MS = 50;

function browserMotionEnabled() {
  return S.embodimentIdentity !== 'robot-mobile';
}

function maybeSendImu(event) {
  if (!browserMotionEnabled()) return;
  if (!isWebSocketOpen()) return;
  const now = Date.now();
  if (now - lastImuSendMs < IMU_MIN_INTERVAL_MS) return;
  const compass = Number(event.webkitCompassHeading);
  const alpha = event.alpha;
  if (!Number.isFinite(compass) && (alpha === null || alpha === undefined)) return;
  lastImuSendMs = now;
  imuSeq += 1;
  sendWebSocketMessage({
    protocol: 'venom-device/1',
    type: 'sensor',
    version: 1,
    stream: 'imu',
    seq: imuSeq,
    sample_ts_ms: now,
    frame_id: 'phone',
    payload: {
      orientation_deg: {
        alpha,
        beta: event.beta,
        gamma: event.gamma,
        absolute: Boolean(event.absolute),
        compass_heading_deg: Number.isFinite(compass) ? compass : null,
      },
    },
  });
}

function startMotionListeners() {
  if (listenersStarted) return;
  listenersStarted = true;
  window.addEventListener('deviceorientation', event => {
    if (!browserMotionEnabled()) return;
    if (event.beta === null && event.alpha === null) return;
    S.gyroBeta = event.beta;
    S.gyroGamma = event.gamma;
    S.gyroAlpha = event.alpha;
    S.gyroEnabled = true;
    maybeSendImu(event);
  });
  window.addEventListener('devicemotion', event => {
    if (!browserMotionEnabled()) return;
    const acceleration = event.accelerationIncludingGravity;
    if (!acceleration || acceleration.x === null) return;
    motionHandler?.(
      acceleration.x,
      acceleration.y,
      acceleration.z,
      performance.now() / 1000,
    );
  });
}

export function initMotionSensor({ onMotion } = {}) {
  motionHandler = onMotion || null;
  if (!browserMotionEnabled()) return;
  if (typeof DeviceOrientationEvent === 'undefined') return;
  if (typeof DeviceOrientationEvent.requestPermission === 'function') {
    S.gyroPermission = 'prompt';
  } else {
    startMotionListeners();
    S.gyroPermission = 'granted';
  }
}

export async function requestMotionPermission() {
  if (!browserMotionEnabled()) return 'disabled';
  if (typeof DeviceOrientationEvent === 'undefined') return 'unsupported';
  if (typeof DeviceOrientationEvent.requestPermission !== 'function') {
    startMotionListeners();
    return 'granted';
  }
  try {
    const state = await DeviceOrientationEvent.requestPermission();
    S.gyroPermission = state;
    if (state === 'granted') startMotionListeners();
    return state;
  } catch (error) {
    console.warn('[gyro] 权限请求失败:', error);
    S.gyroPermission = 'denied';
    return 'denied';
  }
}
