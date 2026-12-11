/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

const byId = id => document.getElementById(id);

export function bindMobileRefs(refs) {
  Object.assign(refs, {
    btnMobileSettings: byId('btnMobileSettings'),
    btnMobileTopSettings: byId('btnMobileTopSettings'),
    btnMobileSettingsClose: byId('btnMobileSettingsClose'),
    mobileMicrophoneEnabled: byId('mobileMicrophoneEnabled'),
    mobileMicrophoneField: byId('mobileMicrophoneField'),
    mobileSheetBackdrop: byId('mobileSheetBackdrop'),
    mobileStatusDot: byId('mobileStatusDot'),
    mobileStatusText: byId('mobileStatusText'),
    btnMobileStart: byId('btnMobileStart'),
    mobileStartLabel: byId('mobileStartLabel'),
    btnMobileCamera: byId('btnMobileCamera'),
    btnMobilePrioritySpeech: byId('btnMobilePrioritySpeech'),
    btnMobileSwitchCamera: byId('btnMobileSwitchCamera'),
    mobileAvatarDragHandle: byId('mobileAvatarDragHandle'),
    mobileOutputVoice: byId('mobileOutputVoice'),
    mobileSubtitlesEnabled: byId('mobileSubtitlesEnabled'),
  });
}
