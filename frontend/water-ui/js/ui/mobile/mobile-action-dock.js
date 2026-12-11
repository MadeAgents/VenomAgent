/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

import { initMobileCameraStage, setMobileCameraMode } from './mobile-camera-stage.js';
import { ensureMobileSession, initMobileSession } from './mobile-session.js';

export function initMobileActionDock() {
  const sessionOptions = { closeCamera: () => setMobileCameraMode(false) };
  initMobileSession(sessionOptions);
  initMobileCameraStage({
    ensureSession: ensureMobileSession,
  });
}
