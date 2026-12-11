/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

import { startCompanionSession, stopCompanionSession } from '../../features/session/session-controller.js';
import { APP_EVENT, onAppEvent } from '../../core/app-events.js';
import { notifyStateChanged } from '../../core/actions.js';
import { refreshAgentStatus } from '../../features/session/agent-session-controller.js';
import { unlockPlayback } from '../../services/audio-playback.js';
import { S } from '../../core/store.js';
import { isListening, isSessionActive, isSpeaking } from '../../core/selectors.js';
import { D } from '../dom-registry.js';

export function syncMobileUi() {
  const sessionActive = isSessionActive(S);
  const listening = isListening(S);
  const speaking = isSpeaking(S);
  if (D.mobileStartLabel) D.mobileStartLabel.textContent = sessionActive ? '停止' : '启动';
  D.btnMobileStart?.classList.toggle('active', sessionActive);
  if (D.btnMobileStart) D.btnMobileStart.disabled = !!S.mobileSessionBusy;
  if (D.btnMobileCamera) D.btnMobileCamera.disabled = !!S.mobileSessionBusy;
  if (D.btnMobilePrioritySpeech) {
    D.btnMobilePrioritySpeech.disabled = (
      !S.capturing || !S.micReady || S.mobileSessionBusy || S.micOnlyActive
    );
  }
  document.body.classList.toggle('mobile-listening', listening);
  document.body.classList.toggle('mobile-speaking', speaking);

  let status = '准备就绪';
  let dotClass = '';
  if (!S.wsReady) status = '正在连接';
  else if (speaking) { status = '正在回复'; dotClass = 'busy'; }
  else if (listening) { status = '正在聆听'; dotClass = 'busy'; }
  else if (S.capturing) {
    status = S.micOnlyActive ? '麦克风已静音' : '已启动 · 随时可以说话';
    dotClass = S.micOnlyActive ? '' : 'ready';
  } else if (S.agentRunning) { status = '已启动'; dotClass = 'ready'; }
  if (D.mobileStatusText) D.mobileStatusText.textContent = status;
  if (D.mobileStatusDot) D.mobileStatusDot.className = `mobile-status-dot ${dotClass}`.trim();
}

export function ensureMobileSession() {
  return toggleMobileSession({ startOnly: true });
}

export async function toggleMobileSession({ closeCamera, startOnly = false } = {}) {
  unlockPlayback();
  if (S.mobileSessionBusy) return;
  S.mobileSessionBusy = true;
  notifyStateChanged('mobile-session-busy', ['session']);
  syncMobileUi();
  try {
    if (!startOnly && (S.agentRunning || S.capturing)) {
      closeCamera?.();
      await stopCompanionSession();
    } else {
      await startCompanionSession();
    }
  } catch (error) {
    console.warn('[mobile] 启停失败:', error);
    alert('启停失败: ' + error.message);
    await refreshAgentStatus().catch(() => {});
  } finally {
    S.mobileSessionBusy = false;
    notifyStateChanged('mobile-session-idle', ['session']);
    syncMobileUi();
  }
}

export function initMobileSession(options) {
  D.btnMobileStart?.addEventListener('click', () => {
    unlockPlayback();
    toggleMobileSession(options);
  });
  onAppEvent(APP_EVENT.STATE_CHANGED, syncMobileUi);
  syncMobileUi();
}
