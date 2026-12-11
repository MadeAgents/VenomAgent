/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';

export function initDesktopCameraPanel() {
  D.toggleCamBtn?.addEventListener('click', () => {
    const visible = D.cameraPanel.classList.toggle('visible');
    document.querySelector('.main-panel')?.classList.toggle('cam-visible', visible);
  });
  if (!D.panelResizeHandle) return;

  const start = (event) => {
    event.preventDefault();
    S.panelResizing = true;
    D.panelResizeHandle.classList.add('active');
    D.cameraPanel.classList.add('resizing');
    S._resizeStartX = event.touches ? event.touches[0].clientX : event.clientX;
    S._resizeStartW = S.panelWidth;
  };
  const move = (event) => {
    if (!S.panelResizing) return;
    const clientX = event.touches ? event.touches[0].clientX : event.clientX;
    S.panelWidth = Math.max(240, Math.min(600, S._resizeStartW + S._resizeStartX - clientX));
    D.cameraPanel.style.setProperty('--cam-panel-w', `${S.panelWidth}px`);
    const mainPanel = document.querySelector('.main-panel.cam-visible');
    if (mainPanel) mainPanel.style.marginRight = `${S.panelWidth}px`;
  };
  const end = () => {
    if (!S.panelResizing) return;
    S.panelResizing = false;
    D.panelResizeHandle.classList.remove('active');
    D.cameraPanel.classList.remove('resizing');
    document.documentElement.style.setProperty('--cam-panel-w', `${S.panelWidth}px`);
    const mainPanel = document.querySelector('.main-panel.cam-visible');
    if (mainPanel) mainPanel.style.marginRight = '';
  };

  D.panelResizeHandle.addEventListener('mousedown', start);
  D.panelResizeHandle.addEventListener('touchstart', start, { passive: false });
  window.addEventListener('mousemove', move);
  window.addEventListener('touchmove', move, { passive: false });
  window.addEventListener('mouseup', end);
  window.addEventListener('touchend', end);
}
