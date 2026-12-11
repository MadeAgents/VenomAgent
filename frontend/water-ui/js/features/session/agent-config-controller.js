/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { updateAgentConfig } from '../../services/agent-client.js';
import { applyAgentStatus } from './agent-status-controller.js';

async function updateConfig(patch) {
  const status = await updateAgentConfig(patch);
  applyAgentStatus(status);
  return status;
}

export function setProactiveEnabled(value) {
  return updateConfig({ proactive_enabled: !!value });
}

export function setOutputVoice(value) {
  return updateConfig({ output_voice: value || 'Ethan' });
}

export function setVadThreshold(value) {
  return updateConfig({ vad_threshold: Math.max(0, Math.min(1, Number(value) || 0.6)) });
}

export function setSilenceDetectionEnabled(value) {
  const enabled = value === true || value === 'true' || value === 'on' || value === '1';
  return updateConfig({ silence_detection_enabled: enabled });
}

export function setAudioMode(value) {
  return updateConfig({ use_tts: value === 'tts' });
}

export function setModelType(value) {
  return updateConfig({ model_type: value });
}

export function setSilenceRmsThreshold(value) {
  return updateConfig({ silence_rms_threshold: Math.max(0, Math.min(0.1, Number(value) || 0.001)) });
}

export function setThinkingEnabled(value) {
  const enabled = value === true || value === 'true' || value === 'on' || value === '1';
  return updateConfig({ thinking_enabled: enabled });
}

export function setThinkingProactiveEnabled(value) {
  const enabled = value === true || value === 'true' || value === 'on' || value === '1';
  return updateConfig({ thinking_proactive_enabled: enabled });
}

export function setThinkingEffort(value) {
  return updateConfig({ thinking_effort: value || '' });
}
