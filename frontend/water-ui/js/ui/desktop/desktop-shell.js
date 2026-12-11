/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { D } from '../dom-registry.js';
import { initMissionPanelDrag } from '../shared/mission-panel-drag.js';
import { initDesktopCameraPanel } from './desktop-camera-panel.js';
import { initDesktopSettings } from './desktop-settings.js';
import { mountDesktopTemplate } from './desktop-template.js';

export function mountDesktopShell(root) {
  mountDesktopTemplate(root);
}

export function initDesktopShell() {
  initMissionPanelDrag(D.missionPanel);
  initDesktopSettings();
  initDesktopCameraPanel();
}
