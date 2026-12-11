/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

import { setOutputVoice } from '../../features/session/agent-config-controller.js';
import {
  microphoneEnabledPreference,
  setMicrophoneEnabled,
} from '../../features/media/media-session-controller.js';
import { readPreference, writePreference } from '../../services/preferences.js';
import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';
import { setSettingsOpen } from '../shared/settings-panel.js';

const SUBTITLES_KEY = 'water-ui.mobile-subtitles.v1';

function openSettingsToggle() {
  setSettingsOpen(!D.settingsPanel.classList.contains('open'));
}

export function initMobileSettingsSheet() {
  const saved = readPreference(SUBTITLES_KEY);
  if (saved !== null && D.mobileSubtitlesEnabled) D.mobileSubtitlesEnabled.checked = saved !== 'off';
  document.body.classList.toggle('mobile-subtitles-off', D.mobileSubtitlesEnabled?.checked === false);
  if (D.mobileMicrophoneEnabled) {
    D.mobileMicrophoneEnabled.checked = microphoneEnabledPreference();
  }
  if (D.mobileMicrophoneField) D.mobileMicrophoneField.hidden = S.audioSource !== 'browser';
  D.btnMobileSettings?.addEventListener('click', openSettingsToggle);
  D.btnMobileTopSettings?.addEventListener('click', openSettingsToggle);
  D.btnMobileSettingsClose?.addEventListener('click', () => setSettingsOpen(false));
  D.mobileSheetBackdrop?.addEventListener('click', () => setSettingsOpen(false));
  D.mobileOutputVoice?.addEventListener('change', async () => {
    try {
      S.avatarVoiceDefaultActive = false;
      await setOutputVoice(D.mobileOutputVoice.value);
    } catch (error) {
      console.warn('[agent] 输出音色更新失败:', error);
      alert('输出音色更新失败: ' + error.message);
    }
  });
  D.mobileSubtitlesEnabled?.addEventListener('change', () => {
    const enabled = D.mobileSubtitlesEnabled.checked;
    document.body.classList.toggle('mobile-subtitles-off', !enabled);
    writePreference(SUBTITLES_KEY, enabled ? 'on' : 'off');
  });
  D.mobileMicrophoneEnabled?.addEventListener('change', () => {
    setMicrophoneEnabled(D.mobileMicrophoneEnabled.checked);
  });
}
