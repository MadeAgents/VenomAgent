/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { D } from '../dom-registry.js';
import { setSettingsOpen } from '../shared/settings-panel.js';

export function initDesktopSettings() {
  D.btnSettings?.addEventListener('click', () => {
    setSettingsOpen(!D.settingsPanel.classList.contains('open'));
  });
}
