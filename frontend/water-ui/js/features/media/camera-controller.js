/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { notifyStateChanged } from '../../core/actions.js';
import { S } from '../../core/store.js';
import { isMobileLayout } from '../../core/layout-resolver.js';
import { mobileCameraEnabled, cameraDevices, cameraName, actualResolution, changeMobileCamera } from '../../services/mobile-camera.js';
import {
  getVideoConstraints,
  rememberCameraDevice,
  switchCameraTrack,
} from '../../services/camera-device-service.js';
import { D } from '../../ui/dom-registry.js';
import {
  bindCameraPreviewStream,
  capturePreviewFrame,
  clearCameraPreviewStream,
  usesBrowserCamera,
} from '../../ui/shared/camera-preview.js';
import {
  renderCameraReady,
  renderCameraSwitching,
} from '../../ui/shared/media-status-view.js';
import {
  startVideoFramePipeline,
  stopVideoFramePipeline,
} from './media-uplink.js';

export { getVideoConstraints, rememberCameraDevice, usesBrowserCamera };
export const captureFrame = capturePreviewFrame;
export { bindCameraPreviewStream, clearCameraPreviewStream };

let deviceListRequest = 0;
export async function updateSwitchCameraButton() {
  const request = ++deviceListRequest;
  const mobile = mobileCameraEnabled();
  const select = document.getElementById('mobileCameraSelect');
  const resolution = document.getElementById('mobileResolutionSelect');
  for (const id of ['mobileCameraField', 'mobileResolutionField']) {
    const field = document.getElementById(id);
    if (field) field.hidden = !mobile;
  }
  if (select) select.disabled = true;
  if (resolution) {
    resolution.disabled = !mobile || !S.capturing || S.cameraSwitching;
    resolution.value = actualResolution(S.mediaStream?.getVideoTracks()[0]);
  }
  const canSwitch = isMobileLayout() && S.capturing && usesBrowserCamera();
  const button = D.btnMobileSwitchCamera;
  if (!button) return;
  button.hidden = !canSwitch;
  button.textContent = S.cameraFacingMode === 'user' ? '切后摄' : '切前摄';
  button.disabled = S.cameraSwitching;
  if (!mobile || !S.capturing) return;
  button.textContent = '设置';
  button.disabled = S.cameraSwitching;
  try {
    const devices = await cameraDevices();
    if (request !== deviceListRequest || !S.capturing || !mobileCameraEnabled()) return;
    if (select) {
      select.replaceChildren(...devices.map(device => {
        const option = document.createElement('option');
        option.value = device.deviceId;
        option.textContent = cameraName(device, devices);
        return option;
      }));
      select.value = S.mediaStream?.getVideoTracks()[0]?.getSettings().deviceId || '';
      select.disabled = S.cameraSwitching || devices.length < 2;
    }
    button.textContent = '设置';
    button.disabled = S.cameraSwitching;
  } catch (_) { /* Keep controls disabled when enumeration is unavailable. */ }
}

export async function switchCamera(event) {
  if (mobileCameraEnabled()) {
    await switchMobileCamera(event);
    return;
  }
  if (!isMobileLayout() || !S.capturing || S.cameraSwitching) return;
  if (!navigator.mediaDevices?.getUserMedia) return;
  const targetFacingMode = S.cameraFacingMode === 'user' ? 'environment' : 'user';
  S.cameraSwitching = true;
  S.cameraReady = false;
  renderCameraSwitching();
  updateSwitchCameraButton();
  clearCameraPreviewStream();
  stopVideoFramePipeline();
  try {
    const result = await switchCameraTrack(targetFacingMode);
    await bindCameraPreviewStream(S.mediaStream);
    S.cameraReady = true;
    renderCameraReady(true);
    startVideoFramePipeline(S.mediaStream?.getVideoTracks()[0]);
    console.log('[video] 已切换摄像头:', result.track.getSettings());
  } catch (error) {
    console.warn('[video] 摄像头切换失败:', error.message);
    alert(`摄像头切换失败: ${error.message}`);
    if (error.cameraRestored) {
      await bindCameraPreviewStream(S.mediaStream);
      S.cameraReady = true;
      renderCameraReady(true);
      startVideoFramePipeline(S.mediaStream?.getVideoTracks()[0]);
    } else {
      S.cameraReady = false;
      renderCameraReady(false);
    }
  } finally {
    S.cameraSwitching = false;
    updateSwitchCameraButton();
    notifyStateChanged('camera-switch-finished', ['media']);
  }
}

async function switchMobileCamera(event) {
  if (!S.capturing || S.cameraSwitching) return;
  const stream = S.mediaStream;
  const currentId = stream?.getVideoTracks()[0]?.getSettings().deviceId;
  const resolution = event?.target?.id === 'mobileResolutionSelect' ? event.target.value : '';
  let targetId = event?.target?.id === 'mobileCameraSelect' ? event.target.value : currentId;
  const isCurrent = () => S.capturing && S.mediaStream === stream;
  let changing = false;
  S.cameraSwitching = true;
  updateSwitchCameraButton();
  try {
    if (!resolution && event?.target?.id !== 'mobileCameraSelect') {
      const devices = await cameraDevices();
      if (!isCurrent()) return;
      targetId = devices[(devices.findIndex(device => device.deviceId === currentId) + 1) % devices.length]?.deviceId;
    }
    if (!targetId || (!resolution && targetId === currentId)) return;
    changing = true;
    S.cameraReady = false;
    renderCameraSwitching();
    clearCameraPreviewStream();
    stopVideoFramePipeline();
    await changeMobileCamera(targetId, resolution, bindCameraPreviewStream);
  } catch (error) {
    if (isCurrent()) alert(`摄像头切换失败: ${error.message}`);
  } finally {
    if (isCurrent()) {
      if (changing) {
        const track = stream?.getVideoTracks()[0];
        S.cameraReady = Boolean(track?.readyState === 'live' && D.camVideo.srcObject);
        if (!S.cameraReady) clearCameraPreviewStream();
        renderCameraReady(S.cameraReady);
        if (S.cameraReady) startVideoFramePipeline(track);
      }
      S.cameraSwitching = false;
      updateSwitchCameraButton();
      notifyStateChanged('camera-switch-finished', ['media']);
    }
  }
}
