/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { D } from '../dom-registry.js';
import { initMissionPanelDrag } from '../shared/mission-panel-drag.js';
import { initMobileActionDock } from './mobile-action-dock.js';
import { initMobileAvatarDrag, readMobileAvatarPreference } from './mobile-avatar.js';
import { initMobileSettingsSheet } from './mobile-settings-sheet.js';
import { initMobileThinking } from './mobile-thinking.js';
import { mountMobileTemplate } from './mobile-template.js';
import { initMobilePreviewLock } from './mobile-preview-lock.js';

export { syncMobileUi } from './mobile-session.js';

export function mountMobileShell(root) {
  mountMobileTemplate(root);
}

export function initMobileShell() {
  readMobileAvatarPreference();
  if (D.missionPanel) D.missionPanel.open = false;
  initMissionPanelDrag(D.missionPanel);
  initMobileAvatarDrag();
  initMobileThinking();
  initMobileSettingsSheet();

  initMobileActionDock();
  initMobilePreviewLock();
}
