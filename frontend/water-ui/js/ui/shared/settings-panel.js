/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { isMobileLayout } from '../../core/layout-resolver.js';
import { D } from '../dom-registry.js';

export function setSettingsOpen(open) {
  const next = !!open;
  D.settingsPanel?.classList.toggle('open', next);
  D.btnSettings?.classList.toggle('open', next);
  D.btnMobileSettings?.setAttribute('aria-expanded', String(next));
  D.btnMobileTopSettings?.setAttribute('aria-expanded', String(next));
  document.body.classList.toggle('mobile-settings-open', next && isMobileLayout());
}
