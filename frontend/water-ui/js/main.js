/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S, initState } from './core/store.js';
import { initBrowserTtsControl } from './services/browser-tts.js';
import { initDomRefs } from './ui/dom-registry.js';
import { applyLayoutClass } from './core/layout-resolver.js';
import { drainAudio } from './services/audio-capture-service.js';
import { initMotionSensor } from './services/motion-sensor.js';
import { connectAgentSocket } from './features/session/connection-controller.js';
import { requestLocation } from './features/session/location-controller.js';
import { refreshAgentStatus } from './features/session/agent-session-controller.js';
import { initMediaControls } from './features/media/media-session-controller.js';
import { captureFrame } from './features/media/camera-controller.js';
import { sendMediaPackage } from './features/media/media-uplink.js';
import { initAvatarStage } from './features/avatar/avatar-stage.js';
import {
  applyAvatarVariant,
  initAvatarPreferences,
} from './features/avatar/avatar-preferences-controller.js';
import { initRadialPoints } from './features/avatar/avatar-physics.js';
import { startAvatarRuntime } from './features/avatar/avatar-runtime.js';
import { renderFaceOverlay } from './features/avatar/face-overlay-renderer.js';
import { hideAvatarDialogue } from './ui/shared/avatar-dialogue-view.js';
import { applyDeviceMotion } from './features/interaction/motion-controller.js';
import { initPointerController } from './features/interaction/pointer-controller.js';
import { initDesktopShell, mountDesktopShell } from './ui/desktop/desktop-shell.js';
import { initMobileShell, mountMobileShell } from './ui/mobile/mobile-shell.js';
import { initSharedControlBindings } from './ui/shared/control-bindings.js';

function runFrameTasks(dt) {
  renderFaceOverlay();
  S.tickAccum += dt * 1000;
  if (S.tickAccum >= S.TICK_MS) {
    S.tickAccum -= S.TICK_MS;
    sendMediaPackage(false, drainAudio, captureFrame);
  }
  S.locTimer += dt;
  if (S.locTimer > 30) {
    S.locTimer = 0;
    requestLocation();
  }
}

export function bootstrapApp() {
  const layoutMode = applyLayoutClass();
  const appRoot = document.getElementById('appRoot');
  if (!appRoot) throw new Error('Missing #appRoot mount point');
  if (layoutMode === 'mobile') mountMobileShell(appRoot);
  else mountDesktopShell(appRoot);
  initDomRefs(layoutMode);
  initState();
  initAvatarStage();
  initAvatarPreferences();
  initRadialPoints();
  if (layoutMode === 'mobile') initMobileShell();
  else initDesktopShell();
  initSharedControlBindings();
  initBrowserTtsControl();
  initPointerController();
  hideAvatarDialogue();
  connectAgentSocket();
  requestLocation();
  initMediaControls();
  refreshAgentStatus()
    .catch(error => console.warn('[agent] 状态获取失败:', error))
    .finally(() => {
      initMotionSensor({ onMotion: applyDeviceMotion });
      if (S.avatarVoiceDefaultActive) applyAvatarVariant({ syncVoice: true });
    });
  startAvatarRuntime({ onFrame: runFrameTasks });
}
