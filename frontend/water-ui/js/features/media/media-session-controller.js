/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { notifyStateChanged, resetMediaUplinkState } from '../../core/actions.js';
import { S } from '../../core/store.js';
import {
  mobileCameraEnabled,
  mobileCameraConstraints,
  defaultMobileCameraConstraints,
  resolveSavedCamera,
} from '../../services/mobile-camera.js';
import {
  drainAudio,
  getBrowserAudioConstraints,
  setMicrophoneSensitivity,
  startAudioCapturePipeline,
  stopAudioCapturePipeline,
  resetAudioCaptureInterval,
} from '../../services/audio-capture-service.js';
import {
  sendMediaPackageImmediately,
  startVideoFramePipeline,
  stopVideoFramePipeline,
} from './media-uplink.js';
import { requestMotionPermission } from '../../services/motion-sensor.js';
import { refreshAgentStatus, startAgent } from '../session/agent-session-controller.js';
import { sendWebSocketMessage } from '../../services/websocket-client.js';
import {
  bindCameraPreviewStream,
  captureFrame,
  clearCameraPreviewStream,
  getVideoConstraints,
  rememberCameraDevice,
  updateSwitchCameraButton,
  usesBrowserCamera,
} from './camera-controller.js';
import { unlockPlayback } from '../../services/audio-playback.js';
import { readPreference, writePreference } from '../../services/preferences.js';
import { D } from '../../ui/dom-registry.js';
import {
  renderCameraReady,
  renderCaptureState,
  renderMicrophoneReady,
  renderMicrophoneSensitivity,
} from '../../ui/shared/media-status-view.js';

const MOBILE_MIC_PREF_KEY = 'water-ui.mobile-microphone.v1';

export function microphoneEnabledPreference() {
  return readPreference(MOBILE_MIC_PREF_KEY) !== 'off';
}

function syncMicrophoneControls(enabled) {
  if (D.mobileMicrophoneEnabled) D.mobileMicrophoneEnabled.checked = enabled;
  if (D.mobileMicrophoneField) D.mobileMicrophoneField.hidden = S.audioSource !== 'browser';
  if (D.btnMicOnly) D.btnMicOnly.classList.toggle('muted', !enabled);
  if (D.micDot) D.micDot.className = enabled ? 'dot on' : 'dot off';
}

export function setMicrophoneEnabled(enabled) {
  const nextEnabled = !!enabled;
  writePreference(MOBILE_MIC_PREF_KEY, nextEnabled ? 'on' : 'off');
  const wasMuted = S.micOnlyActive;
  S.micOnlyActive = !nextEnabled;
  syncMicrophoneControls(nextEnabled);
  if (!S.capturing || S.audioSource !== 'browser') {
    notifyStateChanged('microphone-muted-changed', ['media']);
    return;
  }
  const audioTrack = S.mediaStream?.getAudioTracks()[0];
  if (!nextEnabled && !wasMuted) {
    sendMediaPackageImmediately(drainAudio, captureFrame);
  }
  if (nextEnabled === wasMuted) resetAudioCaptureInterval();
  if (audioTrack) audioTrack.enabled = nextEnabled;
  sendWebSocketMessage({
    type: 'microphone_status',
    state: nextEnabled ? 'active' : 'muted',
    source_ts: Date.now(),
  });
  notifyStateChanged('microphone-muted-changed', ['media']);
}

export async function startCapture({ autoStartAgent = true } = {}) {
  if (S.capturing) return true;
  unlockPlayback();
  resetMediaUplinkState('capture-starting');
  try {
    await refreshAgentStatus();
  } catch (error) {
    console.warn('[media] 获取输入源状态失败，沿用当前配置:', error.message);
  }

  const useBrowserVideo = usesBrowserCamera();
  const useBrowserAudio = S.audioSource === 'browser';
  if (!navigator.mediaDevices?.getUserMedia) {
    alert('浏览器不支持摄像头或麦克风，请使用 HTTPS 或 localhost。');
    return false;
  }

  if (useBrowserVideo || useBrowserAudio) {
    try {
      let preferredVideo = false;
      let savedCamera = null;
      if (useBrowserVideo) {
        if (mobileCameraEnabled()) {
          savedCamera = await resolveSavedCamera();
          preferredVideo = savedCamera
            ? mobileCameraConstraints(savedCamera.deviceId, savedCamera.resolution, savedCamera.facing)
            : defaultMobileCameraConstraints();
        } else {
          preferredVideo = getVideoConstraints();
        }
      }
      try {
        S.mediaStream = await navigator.mediaDevices.getUserMedia({
          video: preferredVideo,
          audio: useBrowserAudio ? getBrowserAudioConstraints() : false,
        });
      } catch (error) {
        // A remembered camera may have been unplugged or re-enumerated; fall
        // back to the default facing-mode request instead of failing capture.
        if (!useBrowserVideo || !mobileCameraEnabled()) throw error;
        const fallbackVideo = defaultMobileCameraConstraints(savedCamera?.facing || S.cameraFacingMode);
        if (JSON.stringify(fallbackVideo) === JSON.stringify(preferredVideo)) throw error;
        S.mediaStream = await navigator.mediaDevices.getUserMedia({
          video: fallbackVideo,
          audio: useBrowserAudio ? getBrowserAudioConstraints() : false,
        });
      }
    } catch (error) {
      console.warn('[media] getUserMedia 失败:', error.message);
      alert(`无法访问摄像头或麦克风: ${error.message}`);
      return false;
    }
  }

  if (!useBrowserAudio && S.mediaStream) {
    S.mediaStream.getAudioTracks().forEach(track => {
      track.stop();
      S.mediaStream.removeTrack(track);
    });
  }

  const videoTrack = S.mediaStream?.getVideoTracks()[0];
  if (videoTrack) {
    rememberCameraDevice(videoTrack);
    try {
      await bindCameraPreviewStream(S.mediaStream);
    } catch (error) {
      if (!mobileCameraEnabled()) throw error;
      stopCapture();
      alert(`无法播放摄像头: ${error.message}`);
      return false;
    }
    S.cameraReady = true;
    renderCameraReady(true);
    startVideoFramePipeline(videoTrack);
  }

  const microphoneReady = useBrowserAudio && startAudioCapturePipeline(S.mediaStream);
  renderMicrophoneReady(microphoneReady);
  if (S.embodimentIdentity !== 'robot-mobile') {
    requestMotionPermission();
  }

  S.capturing = true;
  const micEnabled = microphoneEnabledPreference();
  S.micOnlyActive = microphoneReady ? !micEnabled : false;
  const audioTrack = S.mediaStream?.getAudioTracks()[0];
  if (audioTrack) audioTrack.enabled = !S.micOnlyActive;
  syncMicrophoneControls(!S.micOnlyActive);
  if (microphoneReady) {
    sendWebSocketMessage({
      type: 'microphone_status',
      state: S.micOnlyActive ? 'muted' : 'active',
      source_ts: Date.now(),
    });
  }
  renderCaptureState();
  updateSwitchCameraButton();
  notifyStateChanged('capture-started', ['media']);

  if (autoStartAgent && !S.agentRunning) {
    startAgent().catch(error => console.warn('[media] 自动启动 Agent 失败:', error));
  }
  return true;
}

export function stopCapture() {
  stopVideoFramePipeline();
  if (S.capturing && S.audioSource === 'browser') {
    // Flush the last real PCM packet before the ordered finalize control.
    sendMediaPackageImmediately(drainAudio, captureFrame);
    sendWebSocketMessage({type: 'microphone_status', state: 'stopped', source_ts: Date.now()});
  }
  resetMediaUplinkState('capture-stopping');
  if (S.mediaStream) {
    S.mediaStream.getTracks().forEach(track => track.stop());
    S.mediaStream = null;
  }
  stopAudioCapturePipeline();
  S.cameraReady = false;
  S.capturing = false;
  S.micOnlyActive = !microphoneEnabledPreference();
  S.cameraSwitching = false;
  clearCameraPreviewStream();
  renderCameraReady(false);
  renderMicrophoneReady(false);
  renderCaptureState();
  syncMicrophoneControls(microphoneEnabledPreference());
  updateSwitchCameraButton();
  notifyStateChanged('capture-stopped', ['media']);
}

export function setMicSensitivity(value) {
  const gain = setMicrophoneSensitivity(value);
  renderMicrophoneSensitivity(gain);
}

export function toggleMicrophoneMuted() {
  if (!S.capturing) return;
  const audioTrack = S.mediaStream?.getAudioTracks()[0];
  if (!audioTrack) return;
  setMicrophoneEnabled(S.micOnlyActive);
}

export function initMediaControls() {
  D.btnCapture?.addEventListener('click', () => {
    unlockPlayback();
    if (S.capturing) stopCapture();
    else startCapture();
  });
  D.btnMicOnly?.addEventListener('click', toggleMicrophoneMuted);
}
