/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { APP_EVENT, emitAppEvent, onAppEvent } from '../../core/app-events.js';
import { notifyStateChanged } from '../../core/actions.js';
import { D } from '../../ui/dom-registry.js';
import { applyPresentationStatus } from '../conversation/event-adapter.js';

onAppEvent(APP_EVENT.STATE_CHANGED, ({ reason }) => {
  if (reason === 'agent-command-started' || reason === 'agent-command-finished') {
    if (D.btnAgent) D.btnAgent.disabled = S.agentCommandPending;
  }
});

export function applyAgentStatus(status) {
  S.agentRunning = !!status.running;
  applyPresentationStatus(status);
  if (status.video_source !== undefined && status.video_source !== null) {
    S.videoSource = status.video_source || 'browser';
  }
  if (status.audio_source !== undefined && status.audio_source !== null) {
    S.audioSource = status.audio_source || 'browser';
  }
  if (D.mobileMicrophoneField) {
    D.mobileMicrophoneField.hidden = S.audioSource !== 'browser';
  }
  if (status.embodiment_identity != null && status.embodiment_identity !== '') {
    S.embodimentIdentity = String(status.embodiment_identity);
  }
  if (S.embodimentIdentity === 'robot-mobile') {
    S.gyroEnabled = false;
  }
  if (D.camPlaceholder) {
    D.camPlaceholder.textContent = '浏览器摄像头预览';
  }
  if (D.agentDot) D.agentDot.className = S.agentRunning ? 'dot on' : 'dot off';
  if (D.btnAgent) {
    D.btnAgent.textContent = S.agentRunning ? '停止 Agent' : '启动 Agent';
    D.btnAgent.className = S.agentRunning ? 'btn on' : 'btn off';
    D.btnAgent.disabled = S.agentCommandPending;
  }
  if (D.modelType) D.modelType.disabled = S.agentRunning;
  if (D.proactiveEnabled && status.proactive_enabled != null) {
    D.proactiveEnabled.checked = !!status.proactive_enabled;
  }
  if (status.proactive_enabled != null) S.proactiveEnabledValue = !!status.proactive_enabled;
  if (status.output_voice) {
    if (D.outputVoice) D.outputVoice.value = status.output_voice;
    if (D.mobileOutputVoice) D.mobileOutputVoice.value = status.output_voice;
  }
  if (status.output_voice) S.outputVoiceValue = status.output_voice;
  if (status.vad_threshold != null) {
    S.vadThresholdValue = Number(status.vad_threshold) || 0.6;
    if (D.vadThreshold) D.vadThreshold.value = String(status.vad_threshold);
  }
  if (status.water_ui_camera_fps != null) {
    S.cameraFps = Math.max(1, Math.min(30, Number(status.water_ui_camera_fps) || 25));
  }
  if (status.water_ui_upload_fps != null) {
    S.uploadFps = Math.max(0.1, Math.min(30, Number(status.water_ui_upload_fps) || 25));
    S.TICK_MS = Math.max(1, Math.round(1000 / S.uploadFps));
  }
  if (status.silence_detection_enabled != null) {
    S.silenceDetectionEnabled = !!status.silence_detection_enabled;
    if (D.silenceDetection) D.silenceDetection.value = S.silenceDetectionEnabled ? 'on' : 'off';
  }
  if (status.silence_rms_threshold != null) {
    S.silenceRmsThresholdValue = Number(status.silence_rms_threshold) || 0.001;
    if (D.silenceRmsThreshold) D.silenceRmsThreshold.value = String(S.silenceRmsThresholdValue);
  }
  if (status.use_tts != null) {
    S.useTts = !!status.use_tts;
    if (D.audioMode) D.audioMode.value = 'tts';
  }
  if (status.model_type != null) {
    S.modelTypeValue = status.model_type;
    if (D.modelType) {
      const vlOption = D.modelType.querySelector('option[value="vl"]');
      if (vlOption && status.brain_models) vlOption.textContent = `VL - ${status.brain_models.vl?.model || 'vl'}`;
      D.modelType.value = status.model_type;
    }
    if (D.audioMode) D.audioMode.disabled = status.model_type === 'vl';
    if (status.model_type === 'vl') S.useTts = true;
  }
  if (status.thinking_enabled != null) {
    S.thinkingEnabledValue = !!status.thinking_enabled;
    if (D.thinkingEnabled) D.thinkingEnabled.checked = S.thinkingEnabledValue;
  }
  if (D.thinkingProactiveEnabled && status.thinking_proactive_enabled != null) {
    D.thinkingProactiveEnabled.checked = !!status.thinking_proactive_enabled;
  }
  if (status.thinking_proactive_enabled != null) {
    S.thinkingProactiveEnabledValue = !!status.thinking_proactive_enabled;
  }
  if (D.thinkingEffort && status.thinking_effort != null) {
    D.thinkingEffort.value = String(status.thinking_effort || '');
  }
  if (status.thinking_effort != null) S.thinkingEffortValue = String(status.thinking_effort || '');
  notifyStateChanged('agent-status-applied', ['session', 'media', 'preferences']);
  emitAppEvent(APP_EVENT.AVATAR_DEFAULT_VOICE_SYNC, { status });
}
