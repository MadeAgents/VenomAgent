/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../core/store.js';
import { isMobileLayout } from '../core/layout-resolver.js';

export function getVideoConstraints(
  facingMode = S.cameraFacingMode,
  { exactFacingMode = false, deviceId = '' } = {},
) {
  const cameraFps = Math.max(1, Math.min(30, Number(S.cameraFps) || 25));
  if (isMobileLayout()) {
    return {
      ...(deviceId
        ? { deviceId: { exact: deviceId } }
        : { facingMode: exactFacingMode ? { exact: facingMode } : { ideal: facingMode } }),
      width: { ideal: 640 },
      height: { ideal: 480 },
      frameRate: { ideal: cameraFps },
    };
  }
  return {
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: cameraFps },
  };
}

function inferCameraFacingMode(track, fallback = null) {
  const actual = track?.getSettings().facingMode;
  if (actual === 'user' || actual === 'environment') return actual;
  const label = String(track?.label || '').toLowerCase();
  if (/back|rear|environment|world|后置|背面|主摄/.test(label)) return 'environment';
  if (/front|user|face|前置|正面/.test(label)) return 'user';
  return fallback;
}

export function rememberCameraDevice(track, requestedFacingMode = S.cameraFacingMode) {
  const facingMode = inferCameraFacingMode(track, requestedFacingMode);
  const deviceId = track?.getSettings().deviceId || '';
  S.cameraFacingMode = facingMode;
  if (deviceId) S.cameraDeviceIds[facingMode] = deviceId;
}

export async function resetCameraZoom(track) {
  if (!track?.getCapabilities || !track?.applyConstraints) return;
  try {
    const minimumZoom = Number(track.getCapabilities()?.zoom?.min);
    if (Number.isFinite(minimumZoom)) {
      await track.applyConstraints({ advanced: [{ zoom: minimumZoom }] });
    }
  } catch (error) {
    console.warn('[video] 无法重置摄像头缩放:', error.message);
  }
}

function cameraLabelScore(device, facingMode) {
  const label = String(device.label || '').toLowerCase();
  const target = facingMode === 'environment'
    ? /back|rear|environment|world|后置|背面|主摄/
    : /front|user|face|前置|正面/;
  const opposite = facingMode === 'environment'
    ? /front|user|face|前置|正面/
    : /back|rear|environment|world|后置|背面|主摄/;
  if (target.test(label)) return 2;
  if (opposite.test(label)) return 0;
  return 1;
}

async function getSwitchAttempts(facingMode, currentCamera) {
  const attempts = [
    getVideoConstraints(facingMode),
    getVideoConstraints(facingMode, { exactFacingMode: true }),
  ];
  const rememberedDeviceId = S.cameraDeviceIds[facingMode];
  if (rememberedDeviceId && rememberedDeviceId !== currentCamera.deviceId) {
    attempts.push(getVideoConstraints(facingMode, { deviceId: rememberedDeviceId }));
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const alternatives = devices.filter(device => {
      if (device.kind !== 'videoinput' || !device.deviceId) return false;
      if (currentCamera.deviceId && device.deviceId === currentCamera.deviceId) return false;
      return !(!currentCamera.deviceId && currentCamera.label && device.label === currentCamera.label);
    }).sort((first, second) => (
      cameraLabelScore(second, facingMode) - cameraLabelScore(first, facingMode)
    ));
    for (const device of alternatives) {
      if (device.deviceId !== rememberedDeviceId) {
        attempts.push(getVideoConstraints(facingMode, { deviceId: device.deviceId }));
      }
    }
  } catch (error) {
    console.warn('[video] 无法枚举摄像头，仅使用 facingMode:', error.message);
  }
  return attempts;
}

function isSameOrWrongCamera(track, facingMode, currentCamera) {
  const settings = track.getSettings();
  if (currentCamera.deviceId && settings.deviceId === currentCamera.deviceId) return true;
  if (!currentCamera.deviceId && currentCamera.label && track.label === currentCamera.label) return true;
  const actualFacingMode = inferCameraFacingMode(track);
  return actualFacingMode !== null && actualFacingMode !== facingMode;
}

async function openCamera(facingMode, currentCamera, attempts) {
  let lastError = null;
  for (const video of attempts) {
    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
      const track = stream.getVideoTracks()[0];
      if (!track) throw new Error('未获取到新摄像头视频轨道');
      if (isSameOrWrongCamera(track, facingMode, currentCamera)) {
        stream.getTracks().forEach(item => item.stop());
        lastError = new Error('浏览器返回了当前或方向不匹配的摄像头');
        continue;
      }
      return { stream, track };
    } catch (error) {
      if (stream) stream.getTracks().forEach(item => item.stop());
      lastError = error;
    }
  }
  throw lastError || new Error('没有可用的目标摄像头');
}

export function replaceVideoTrack(videoTrack) {
  const stream = S.mediaStream || new MediaStream();
  for (const existingTrack of stream.getVideoTracks()) {
    if (existingTrack === videoTrack) continue;
    stream.removeTrack(existingTrack);
    existingTrack.stop();
  }
  if (!stream.getVideoTracks().includes(videoTrack)) stream.addTrack(videoTrack);
  S.mediaStream = stream;
  return stream;
}

export async function switchCameraTrack(targetFacingMode) {
  const previousFacingMode = S.cameraFacingMode;
  const oldTrack = S.mediaStream?.getVideoTracks()[0];
  const currentCamera = {
    deviceId: oldTrack?.getSettings().deviceId || '',
    label: oldTrack?.label || '',
  };
  const attempts = await getSwitchAttempts(targetFacingMode, currentCamera);
  if (oldTrack) {
    S.mediaStream.removeTrack(oldTrack);
    oldTrack.stop();
    await new Promise(resolve => setTimeout(resolve, 240));
  }
  try {
    const switched = await openCamera(targetFacingMode, currentCamera, attempts);
    await resetCameraZoom(switched.track);
    replaceVideoTrack(switched.track);
    rememberCameraDevice(switched.track, targetFacingMode);
    return { track: switched.track, restored: false };
  } catch (error) {
    S.cameraFacingMode = previousFacingMode;
    try {
      const restored = await navigator.mediaDevices.getUserMedia({
        video: getVideoConstraints(previousFacingMode),
        audio: false,
      });
      const track = restored.getVideoTracks()[0];
      if (!track) throw new Error('未获取到恢复摄像头轨道');
      await resetCameraZoom(track);
      replaceVideoTrack(track);
      rememberCameraDevice(track, previousFacingMode);
      error.cameraRestored = true;
    } catch (restoreError) {
      error.restoreError = restoreError;
      error.cameraRestored = false;
    }
    throw error;
  }
}
