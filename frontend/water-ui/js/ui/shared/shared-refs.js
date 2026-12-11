/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

const byId = id => document.getElementById(id);

export function bindSharedRefs(refs) {
  Object.assign(refs, {
    canvas: byId('waterCanvas'),
    canvasWrapper: byId('canvasWrapper'),
    cameraPanel: byId('cameraPanel'),
    settingsPanel: byId('settingsPanel'),
    camPlaceholder: byId('camPlaceholder'),
    fluidBtn: byId('fluidBtn'),
    avatarVariantSelect: byId('avatarVariant'),
    micSensitivity: byId('micSensitivity'),
    micSensitivityVal: byId('micSensitivityVal'),
    dialogueBubble: byId('dialogueBubble'),
    dialogueKind: byId('dialogueKind'),
    replyTextEl: byId('replyText'),
    cursorBlink: byId('cursorBlink'),
    reasoningBubble: byId('reasoningBubble'),
    reasoningTextEl: byId('reasoningText'),
    asrBubble: byId('asrBubble'),
    asrKind: byId('asrKind'),
    asrText: byId('asrText'),
    missionPanel: byId('missionPanel'),
    missionCount: byId('missionCount'),
    missionList: byId('missionList'),
    hintText: byId('hintText'),
    camVideoBackdrop: byId('camVideoBackdrop'),
    camVideo: byId('camVideo'),
    faceOverlayCanvas: byId('faceOverlayCanvas'),
    offscreenCanvas: byId('offscreenCanvas'),
  });
  refs.ctx = refs.canvas?.getContext('2d') || null;
  refs.faceOverlayCtx = refs.faceOverlayCanvas?.getContext('2d') || null;
  refs.offCtx = refs.offscreenCanvas?.getContext('2d') || null;
}
