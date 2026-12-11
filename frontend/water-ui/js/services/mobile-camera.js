/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */
import { S } from '../core/store.js';
import { isMobileLayout } from '../core/layout-resolver.js';
import { rememberCameraDevice, replaceVideoTrack } from './camera-device-service.js';

const sizes = { '480': [640, 480], '720': [1280, 720], '1080': [1920, 1080] };
const storageKey = 'water-ui.camera-resolutions.v1';
const cameraStorageKey = 'water-ui.camera-selection.v1';
const preferences = new Map();
const selectedCameras = new Map();
export const mobileCameraEnabled = () => isMobileLayout() && S.videoSource === 'browser';

export function cameraFacing(device) {
  const label = String(device?.label || '').toLowerCase();
  if (/back|rear|environment|后置|背面|主摄/.test(label)) return 'environment';
  if (/front|user|face|前置|正面/.test(label)) return 'user';
  return 'other';
}

export function rememberCameraSelection(facing, index, resolution) {
  const value = {
    facing: facing || '',
    index: Number.isInteger(index) && index >= 0 ? index : 0,
    resolution: resolution || '',
  };
  selectedCameras.set('facing', value.facing);
  selectedCameras.set('index', value.index);
  selectedCameras.set('resolution', value.resolution);
  try {
    localStorage.setItem(cameraStorageKey, JSON.stringify(value));
  } catch (_) { /* Keep session preference when storage is unavailable. */ }
}

export function savedCameraSelection() {
  if (selectedCameras.has('facing')) {
    return {
      facing: selectedCameras.get('facing'),
      index: selectedCameras.get('index'),
      resolution: selectedCameras.get('resolution'),
    };
  }
  try {
    const saved = JSON.parse(localStorage.getItem(cameraStorageKey) || '{}');
    const facing = saved.facing === 'user' || saved.facing === 'environment' ? saved.facing : '';
    const index = Number.isInteger(saved.index) && saved.index >= 0 ? saved.index : 0;
    const resolution = Object.prototype.hasOwnProperty.call(sizes, saved.resolution) ? saved.resolution : '';
    selectedCameras.set('facing', facing);
    selectedCameras.set('index', index);
    selectedCameras.set('resolution', resolution);
    return { facing, index, resolution };
  } catch (_) {
    return { facing: '', index: 0, resolution: '' };
  }
}

export function cameraResolution(deviceId) {
  if (preferences.has(deviceId)) return preferences.get(deviceId);
  try {
    const value = JSON.parse(localStorage.getItem(storageKey) || '{}')[deviceId];
    if (Object.prototype.hasOwnProperty.call(sizes, value)) return value;
  } catch (_) { /* Storage may be blocked. */ }
  return '720';
}

export function mobileCameraConstraints(deviceId, resolution, facing = S.cameraFacingMode) {
  const effectiveDeviceId = deviceId || '';
  const selectedResolution = resolution || cameraResolution(effectiveDeviceId);
  if (!Object.prototype.hasOwnProperty.call(sizes, selectedResolution)) throw new Error('无效的分辨率');
  const size = sizes[selectedResolution];
  // Request sensor coordinates; Android can deliver rotated portrait frames.
  return { ...(effectiveDeviceId ? { deviceId: { exact: effectiveDeviceId } } : { facingMode: { ideal: facing } }),
    width: { ideal: size[0] }, height: { ideal: size[1] },
    frameRate: { ideal: Math.max(1, Math.min(30, Number(S.cameraFps) || 25)) } };
}

export function defaultMobileCameraConstraints(facing = S.cameraFacingMode) {
  const size = sizes['720'];
  return { facingMode: { ideal: facing },
    width: { ideal: size[0] }, height: { ideal: size[1] },
    frameRate: { ideal: Math.max(1, Math.min(30, Number(S.cameraFps) || 25)) } };
}

export function actualResolution(track) {
  const { width = 0, height = 0 } = track?.getSettings?.() || {};
  return Object.keys(sizes).find(key => sizes[key][0] === Math.max(width, height)
    && sizes[key][1] === Math.min(width, height)) || '';
}

export async function cameraDevices() {
  const seen = new Set();
  return (await navigator.mediaDevices.enumerateDevices()).filter(device => {
    if (device.kind !== 'videoinput' || !device.deviceId || seen.has(device.deviceId)) return false;
    seen.add(device.deviceId);
    return true;
  });
}

export function cameraName(device, devices) {
  const label = item => cameraFacing(item) === 'environment' ? '后置'
    : cameraFacing(item) === 'user' ? '前置' : '摄像头';
  const peers = devices.filter(item => label(item) === label(device));
  return label(device) + (peers.length > 1 ? peers.findIndex(item => item.deviceId === device.deviceId) + 1 : '');
}

async function ensureDeviceLabels(facing) {
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
  } catch (_) { /* Permission may be denied; keep current labels. */ }
  if (stream) stream.getTracks().forEach(track => track.stop());
  return cameraDevices();
}

export async function resolveSavedCamera() {
  const saved = savedCameraSelection();
  if (!saved.facing) return null;
  let devices = [];
  try {
    devices = await cameraDevices();
  } catch (_) {
    return { deviceId: '', facing: saved.facing, resolution: saved.resolution };
  }
  if (!devices.some(device => device.label)) {
    try {
      devices = await ensureDeviceLabels(saved.facing);
    } catch (_) {
      return { deviceId: '', facing: saved.facing, resolution: saved.resolution };
    }
  }
  const peers = devices.filter(device => cameraFacing(device) === saved.facing);
  const target = peers[saved.index] || peers[peers.length - 1];
  if (target) return { deviceId: target.deviceId, facing: saved.facing, resolution: saved.resolution };
  // Labels are still unavailable or the saved facing has no peer. Honor the
  // facing preference instead of falling back to the first (usually front) device.
  return { deviceId: '', facing: saved.facing, resolution: saved.resolution };
}

export function cameraTimeout(operation, cleanup, ms = 8000) {
  return new Promise((resolve, reject) => {
    let expired = false;
    const timer = setTimeout(() => {
      expired = true;
      reject(new DOMException('摄像头未返回画面，请选择其他摄像头', 'TimeoutError'));
    }, ms);
    Promise.resolve().then(operation).then(result => {
      clearTimeout(timer);
      if (expired) cleanup?.(result);
      else resolve(result);
    }, error => { clearTimeout(timer); if (!expired) reject(error); });
  });
}

// Only this mobile transaction reopens hardware. Audio stays on the original
// stream; failures (including preview failure) restore the previous camera.
export async function changeMobileCamera(deviceId, resolution, bindPreview) {
  if (!mobileCameraEnabled()) return;
  const stream = S.mediaStream;
  const old = stream?.getVideoTracks()[0];
  if (!old || !deviceId) throw new Error('摄像头未启动');
  const requestedConstraints = mobileCameraConstraints(deviceId, resolution || cameraResolution(deviceId));
  const previous = old.getSettings();
  const previousConstraints = old.getConstraints?.() || {};
  const previousFacing = S.cameraFacingMode;
  const ensureCurrent = opened => {
    if (S.mediaStream === stream) return;
    opened?.getTracks().forEach(track => track.stop());
    throw new DOMException('摄像头切换已取消', 'AbortError');
  };
  async function open(video) {
    ensureCurrent();
    const opened = await cameraTimeout(() => navigator.mediaDevices.getUserMedia({ video, audio: false }),
      late => late.getTracks().forEach(track => track.stop()));
    ensureCurrent(opened);
    const track = opened.getVideoTracks()[0];
    if (!track || track.getSettings().deviceId !== video.deviceId.exact) {
      opened.getTracks().forEach(item => item.stop());
      throw new Error('浏览器未打开所选摄像头');
    }
    replaceVideoTrack(track);
    try {
      await bindPreview(stream);
    } catch (error) {
      // A rejected play promise can arrive after stop/restart as well.
      ensureCurrent(opened);
      throw error;
    }
    ensureCurrent(opened);
    return track;
  }
  stream.removeTrack(old);
  old.stop();
  await new Promise(resolve => setTimeout(resolve, 300));
  try {
    const track = await open(requestedConstraints);
    if (resolution && actualResolution(track) !== resolution) throw new Error('该摄像头不支持所选分辨率');
    rememberCameraDevice(track);
    let devices = [];
    try {
      devices = await cameraDevices();
    } catch (_) { /* Camera switching succeeded; persistence can use the current facing as a fallback. */ }
    const currentDevice = devices.find(item => item.deviceId === deviceId);
    const detectedFacing = cameraFacing(currentDevice);
    const facing = detectedFacing === 'other' ? S.cameraFacingMode : detectedFacing;
    const peers = devices.filter(item => cameraFacing(item) === facing);
    const index = peers.findIndex(item => item.deviceId === deviceId);
    rememberCameraSelection(facing, index >= 0 ? index : 0, resolution || cameraResolution(deviceId));
    if (resolution) {
      preferences.set(deviceId, resolution);
      try {
        const saved = JSON.parse(localStorage.getItem(storageKey) || '{}');
        localStorage.setItem(storageKey, JSON.stringify({ ...saved, [deviceId]: resolution }));
      } catch (_) { /* Keep session preference when storage is unavailable. */ }
    }
  } catch (error) {
    ensureCurrent();
    stream.getVideoTracks().forEach(track => { stream.removeTrack(track); track.stop(); });
    try {
      const restored = await open({ ...previousConstraints, deviceId: { exact: previous.deviceId } });
      rememberCameraDevice(restored, previousFacing);
      error.cameraRestored = true;
    } catch (restoreError) {
      ensureCurrent();
      stream.getVideoTracks().forEach(track => { stream.removeTrack(track); track.stop(); });
      error.cameraRestored = false;
    }
    throw error;
  }
}
