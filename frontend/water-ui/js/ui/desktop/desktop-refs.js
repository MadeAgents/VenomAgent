/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

const byId = id => document.getElementById(id);

export function bindDesktopRefs(refs) {
  Object.assign(refs, {
    toggleCamBtn: byId('toggleCamBtn'),
    panelResizeHandle: byId('panelResizeHandle'),
    btnSettings: byId('btnSettings'),
    thinkingEnabled: byId('thinkingEnabled'),
    thinkingProactiveEnabled: byId('thinkingProactiveEnabled'),
    thinkingEffort: byId('thinkingEffort'),
    modelType: byId('modelType'),
    btnAgent: byId('btnAgent'),
    agentDot: byId('agentDot'),
    proactiveEnabled: byId('proactiveEnabled'),
    vadThreshold: byId('vadThreshold'),
    silenceDetection: byId('silenceDetection'),
    silenceRmsThreshold: byId('silenceRmsThreshold'),
    outputVoice: byId('outputVoice'),
    audioMode: byId('audioMode'),
    btnCapture: byId('btnCapture'),
    btnMicOnly: byId('btnMicOnly'),
    btnPrioritySpeech: byId('btnPrioritySpeech'),
    camDot: byId('camDot'),
    micDot: byId('micDot'),
    dspDot: byId('dspDot'),
    wsDot: byId('wsDot'),
    pkgCount: byId('pkgCount'),
  });
}
