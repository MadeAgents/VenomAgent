/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { bindDesktopRefs } from './desktop/desktop-refs.js';
import { bindMobileRefs } from './mobile/mobile-refs.js';
import { bindSharedRefs } from './shared/shared-refs.js';

export const D = {};

const REQUIRED_SHARED_REFS = [
  'canvas', 'canvasWrapper', 'cameraPanel', 'settingsPanel', 'camPlaceholder',
  'avatarVariantSelect', 'micSensitivity', 'micSensitivityVal',
  'dialogueBubble', 'replyTextEl', 'cursorBlink',
  'reasoningBubble', 'reasoningTextEl', 'asrBubble', 'asrKind', 'asrText',
  'missionPanel', 'missionCount', 'missionList', 'camVideo',
  'faceOverlayCanvas', 'offscreenCanvas', 'ctx', 'faceOverlayCtx', 'offCtx',
];

const REQUIRED_LAYOUT_REFS = {
  desktop: [
    'toggleCamBtn', 'panelResizeHandle', 'btnSettings', 'btnAgent',
    'btnCapture', 'btnMicOnly', 'btnPrioritySpeech',
  ],
  mobile: [
    'btnMobileSettings', 'btnMobileTopSettings', 'btnMobileStart', 'btnMobileCamera',
    'btnMobilePrioritySpeech', 'btnMobileSwitchCamera',
    'mobileOutputVoice', 'mobileSubtitlesEnabled', 'mobileMicrophoneEnabled', 'mobileAvatarDragHandle',
  ],
};

function assertRequiredRefs(layoutMode) {
  const required = [...REQUIRED_SHARED_REFS, ...(REQUIRED_LAYOUT_REFS[layoutMode] || [])];
  const missing = required.filter(key => !D[key]);
  if (missing.length) {
    throw new Error(`Incomplete ${layoutMode} shell: missing ${missing.join(', ')}`);
  }
}

export function initDomRefs(layoutMode) {
  for (const key of Object.keys(D)) delete D[key];
  bindSharedRefs(D);
  if (layoutMode === 'mobile') bindMobileRefs(D);
  else bindDesktopRefs(D);
  assertRequiredRefs(layoutMode);
  return D;
}
