/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { startCapture, stopCapture } from '../media/media-session-controller.js';
import { refreshAgentStatus, startAgent, stopAgent } from './agent-session-controller.js';
import { S } from '../../core/store.js';

export async function startCompanionSession() {
  // Backend state and this browser's capture state are independent.
  // A denied media request must remain retryable without stopping the backend.
  if (!S.capturing && !await startCapture({ autoStartAgent: false })) return false;
  if (!S.agentRunning) await startAgent();
  return true;
}

export async function stopCompanionSession() {
  if (S.capturing) stopCapture();
  if (S.agentRunning) await stopAgent();
}

export async function toggleAgentSession() {
  try {
    if (S.agentRunning) await stopAgent();
    else await startAgent();
  } catch (error) {
    await refreshAgentStatus().catch(() => {});
    throw error;
  }
}
