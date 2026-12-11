/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { notifyStateChanged } from '../../core/actions.js';
import { S } from '../../core/store.js';
import { drainAudio } from '../../services/audio-capture-service.js';
import { captureFrame } from '../../features/media/camera-controller.js';
import { sendMediaPackage } from '../../features/media/media-uplink.js';
import { setMicSensitivity } from '../../features/media/media-session-controller.js';
import { showAsrCaption } from './asr-caption.js';
import {
  beginPrioritySpeech,
  releasePrioritySpeech,
} from '../../features/conversation/priority-speech-controller.js';
import { refreshAgentStatus } from '../../features/session/agent-session-controller.js';
import {
  setAudioMode,
  setModelType,
  setOutputVoice,
  setProactiveEnabled,
  setSilenceDetectionEnabled,
  setSilenceRmsThreshold,
  setThinkingEffort,
  setThinkingEnabled,
  setThinkingProactiveEnabled,
  setVadThreshold,
} from '../../features/session/agent-config-controller.js';
import { toggleAgentSession } from '../../features/session/session-controller.js';
import { recalcAvatarStage } from '../../features/avatar/avatar-stage.js';
import { D } from '../dom-registry.js';

function bindPrioritySpeech() {
  let activePointerId = null;
  let activePointerButton = null;

  function clearActivePointer() {
    if (activePointerId !== null
        && activePointerButton?.hasPointerCapture?.(activePointerId)) {
      activePointerButton.releasePointerCapture(activePointerId);
    }
    activePointerId = null;
    activePointerButton = null;
  }

  function start(event) {
    event?.preventDefault();
    if (event?.pointerId !== undefined && event.isPrimary === false) return;
    if (S.prioritySpeechActive || S.prioritySpeechDraining || !S.capturing || !S.micReady) return;
    const captureId = `priority-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
    S.audioChunks = [];
    if (!beginPrioritySpeech(captureId)) return;
    showAsrCaption('listening', '请讲话…');
    for (const button of [D.btnPrioritySpeech, D.btnMobilePrioritySpeech]) {
      if (!button) continue;
      button.classList.add('active');
      const label = button === D.btnMobilePrioritySpeech
        ? button.querySelector('span:last-child') : button;
      if (label) label.textContent = '正在听';
    }
    if (event?.pointerId !== undefined) {
      activePointerId = event.pointerId;
      activePointerButton = event.currentTarget;
      try {
        activePointerButton?.setPointerCapture?.(activePointerId);
      } catch (error) {
        console.debug('[priority-speech] 无法捕获触摸指针:', error);
      }
    }
    notifyStateChanged('priority-speech-started', ['media']);
  }

  function end(event) {
    if (event?.pointerId !== undefined
        && activePointerId !== null
        && event.pointerId !== activePointerId) return;
    event?.preventDefault();
    if (!S.prioritySpeechActive) {
      clearActivePointer();
      return;
    }
    releasePrioritySpeech(() => sendMediaPackage(true, drainAudio, captureFrame));
    for (const button of [D.btnPrioritySpeech, D.btnMobilePrioritySpeech]) {
      if (!button) continue;
      button.classList.remove('active');
      const label = button === D.btnMobilePrioritySpeech
        ? button.querySelector('span:last-child') : button;
      if (label) label.textContent = '按住说话';
    }
    clearActivePointer();
    notifyStateChanged('priority-speech-ended', ['media']);
  }

  for (const button of [D.btnPrioritySpeech, D.btnMobilePrioritySpeech]) {
    if (!button) continue;
    button.addEventListener('pointerdown', start);
    button.addEventListener('keydown', event => {
      if ((event.key === ' ' || event.key === 'Enter') && !event.repeat) start(event);
    });
    button.addEventListener('keyup', event => {
      if (event.key === ' ' || event.key === 'Enter') end(event);
    });
  }
  window.addEventListener('pointerup', end);
  window.addEventListener('pointercancel', end);
  window.addEventListener('blur', end);
  window.addEventListener('pagehide', end);
}

function bindAgentSettings() {
  D.btnAgent?.addEventListener('click', async () => {
    try {
      await toggleAgentSession();
    } catch (error) {
      console.warn('[agent] 启停失败:', error);
      alert(`Agent 启停失败: ${error.message}`);
      await refreshAgentStatus().catch(() => {});
    }
  });
  D.proactiveEnabled?.addEventListener('change', () => {
    setProactiveEnabled(D.proactiveEnabled.checked).catch(error => {
      console.warn('[agent] 主动开口切换失败:', error);
    });
  });
  D.outputVoice?.addEventListener('change', () => {
    S.avatarVoiceDefaultActive = false;
    setOutputVoice(D.outputVoice.value).catch(error => console.warn('[agent] 音色更新失败:', error));
  });
  D.audioMode?.addEventListener('change', () => {
    setAudioMode(D.audioMode.value).catch(error => console.warn('[agent] 音频模式更新失败:', error));
  });
  D.modelType?.addEventListener('change', () => {
    const value = D.modelType.value;
    if (value === 'vl') {
      D.audioMode.value = 'tts';
      D.audioMode.disabled = true;
      S.useTts = true;
    } else {
      D.audioMode.disabled = false;
    }
    setModelType(value).catch(error => console.warn('[agent] 模型类型更新失败:', error));
  });
  D.vadThreshold?.addEventListener('change', () => {
    setVadThreshold(D.vadThreshold.value).catch(error => console.warn('[agent] VAD 阈值更新失败:', error));
  });
  D.silenceDetection?.addEventListener('change', () => {
    setSilenceDetectionEnabled(D.silenceDetection.value === 'on')
      .catch(error => console.warn('[agent] 静音检测更新失败:', error));
  });
  D.silenceRmsThreshold?.addEventListener('change', () => {
    setSilenceRmsThreshold(D.silenceRmsThreshold.value)
      .catch(error => console.warn('[agent] 静音阈值更新失败:', error));
  });
  D.micSensitivity?.addEventListener('input', () => setMicSensitivity(D.micSensitivity.value));
  D.thinkingEnabled?.addEventListener('change', () => {
    setThinkingEnabled(D.thinkingEnabled.checked).catch(error => console.warn('[thinking] 更新失败:', error));
  });
  D.thinkingProactiveEnabled?.addEventListener('change', () => {
    setThinkingProactiveEnabled(D.thinkingProactiveEnabled.checked)
      .catch(error => console.warn('[thinking] 更新失败:', error));
  });
  D.thinkingEffort?.addEventListener('change', () => {
    setThinkingEffort(D.thinkingEffort.value).catch(error => console.warn('[thinking] 更新失败:', error));
  });
}

export function initSharedControlBindings() {
  D.fluidBtn?.addEventListener('click', () => {
    S.fluidAnimEnabled = !S.fluidAnimEnabled;
    D.fluidBtn.className = S.fluidAnimEnabled ? 'btn on' : 'btn off';
  });
  bindAgentSettings();
  bindPrioritySpeech();
  window.addEventListener('resize', recalcAvatarStage);
  window.addEventListener('orientationchange', () => setTimeout(recalcAvatarStage, 200));
}
