/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { notifyStateChanged } from '../../core/actions.js';
import { S } from '../../core/store.js';
import { fetchAgentStatus, postAgentCommand } from '../../services/agent-client.js';
import { stopAllPlayback } from '../../services/audio-playback.js';
import { applyAgentStatus } from './agent-status-controller.js';
import {
  setOutputVoice,
  setProactiveEnabled,
  setSilenceDetectionEnabled,
  setSilenceRmsThreshold,
  setVadThreshold,
} from './agent-config-controller.js';

export async function refreshAgentStatus() {
  const status = await fetchAgentStatus();
  applyAgentStatus(status);
  return status;
}

export async function startAgent() {
  S.agentCommandPending = true;
  notifyStateChanged('agent-command-started', ['session']);
  try {
    const result = await postAgentCommand('/start');
    applyAgentStatus({ ...result, running: result.status !== 'stopped' });
    await setProactiveEnabled(S.proactiveEnabledValue);
    await setVadThreshold(S.vadThresholdValue);
    await setSilenceDetectionEnabled(S.silenceDetectionEnabled);
    await setSilenceRmsThreshold(S.silenceRmsThresholdValue);
    await setOutputVoice(S.outputVoiceValue);
    return result;
  } finally {
    S.agentCommandPending = false;
    notifyStateChanged('agent-command-finished', ['session']);
  }
}

export async function stopAgent() {
  S.agentCommandPending = true;
  notifyStateChanged('agent-command-started', ['session']);
  try {
    const result = await postAgentCommand('/stop');
    applyAgentStatus({ ...result, running: false });
    stopAllPlayback();
    return result;
  } finally {
    S.agentCommandPending = false;
    notifyStateChanged('agent-command-finished', ['session']);
  }
}
