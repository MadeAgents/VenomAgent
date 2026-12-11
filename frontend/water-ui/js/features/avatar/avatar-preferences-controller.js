/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { APP_EVENT, onAppEvent } from '../../core/app-events.js';
import { S } from '../../core/store.js';
import { setOutputVoice } from '../session/agent-config-controller.js';
import { D } from '../../ui/dom-registry.js';

const AVATAR_DEFAULT_VOICE = {
  classic: 'Ethan',
  sunny: 'Maia',
  littleO: 'Peter',
};

const AVATAR_ARIA_LABEL = {
  classic: '黑色水滴角色',
  sunny: '太阳蛋水滴角色',
  littleO: '小O淡绿色水滴角色',
};

let avatarVoiceUpdating = false;

export async function applyAvatarVariant({ syncVoice = true } = {}) {
  S.avatarVariant = D.avatarVariantSelect?.value || 'classic';
  D.canvas?.setAttribute(
    'aria-label',
    AVATAR_ARIA_LABEL[S.avatarVariant] || AVATAR_ARIA_LABEL.classic,
  );
  const voiceSelect = D.outputVoice || D.mobileOutputVoice;
  if (!syncVoice || !voiceSelect) return;

  S.avatarVoiceDefaultActive = true;
  const defaultVoice = AVATAR_DEFAULT_VOICE[S.avatarVariant] || 'Ethan';
  if (voiceSelect.value === defaultVoice || avatarVoiceUpdating) return;

  avatarVoiceUpdating = true;
  try {
    voiceSelect.value = defaultVoice;
    await setOutputVoice(defaultVoice);
  } catch (error) {
    console.warn('[agent] 形象默认音色更新失败:', error);
  } finally {
    avatarVoiceUpdating = false;
  }
}

export function initAvatarPreferences() {
  D.avatarVariantSelect?.addEventListener('change', () => {
    applyAvatarVariant({ syncVoice: true });
  });
  onAppEvent(APP_EVENT.AVATAR_DEFAULT_VOICE_SYNC, () => {
    if (S.avatarVoiceDefaultActive) applyAvatarVariant({ syncVoice: true });
  });
}
