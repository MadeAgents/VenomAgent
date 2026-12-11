/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { readJsonPreference, writeJsonPreference } from '../../services/preferences.js';
import { D } from '../dom-registry.js';

const POSITION_KEY = 'water-ui.mobile-avatar-position.v1';

export function readMobileAvatarPreference() {
  try {
    const saved = readJsonPreference(POSITION_KEY);
    if (saved && (saved.side === 'left' || saved.side === 'right')) {
      S.mobileAvatarPosition = {
        side: saved.side,
        y: Math.max(0.04, Math.min(0.72, Number(saved.y) || 0.12)),
      };
    }
  } catch (error) {
    console.warn('[mobile] 无法读取形象位置:', error);
  }
}

export function applyMobileAvatarPosition() {
  if (!S.mobileCameraMode || !D.canvasWrapper) return;
  const rect = D.canvasWrapper.getBoundingClientRect();
  const edge = 14;
  const dockSpace = window.matchMedia('(orientation: landscape)').matches ? 12 : 98;
  const maxTop = Math.max(edge, window.innerHeight - (rect.height || 120) - dockSpace);
  const top = Math.max(edge + 42, Math.min(maxTop, S.mobileAvatarPosition.y * window.innerHeight));
  const left = S.mobileAvatarPosition.side === 'left'
    ? edge
    : Math.max(edge, window.innerWidth - (rect.width || 120) - edge);
  Object.assign(D.canvasWrapper.style, {
    left: `${left}px`, right: 'auto', top: `${top}px`, bottom: 'auto', transform: 'none',
  });
}

export function clearMobileAvatarPositionStyle() {
  for (const property of ['left', 'right', 'top', 'bottom', 'transform']) {
    D.canvasWrapper?.style.removeProperty(property);
  }
}

export function initMobileAvatarDrag() {
  const handle = D.mobileAvatarDragHandle;
  if (!handle) return;
  let drag = null;
  handle.addEventListener('pointerdown', event => {
    if (!S.mobileCameraMode) return;
    event.preventDefault();
    event.stopPropagation();
    const rect = D.canvasWrapper.getBoundingClientRect();
    drag = {
      pointerId: event.pointerId,
      offsetX: event.clientX - rect.left,
      offsetY: event.clientY - rect.top,
    };
    handle.setPointerCapture?.(event.pointerId);
  });
  handle.addEventListener('touchstart', event => event.stopPropagation(), { passive: true });
  handle.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.pointerId) return;
    event.preventDefault();
    const rect = D.canvasWrapper.getBoundingClientRect();
    const edge = 8;
    const dockSpace = window.matchMedia('(orientation: landscape)').matches ? 8 : 94;
    D.canvasWrapper.style.left = `${Math.max(edge, Math.min(window.innerWidth - rect.width - edge, event.clientX - drag.offsetX))}px`;
    D.canvasWrapper.style.top = `${Math.max(edge + 38, Math.min(window.innerHeight - rect.height - dockSpace, event.clientY - drag.offsetY))}px`;
    D.canvasWrapper.style.right = 'auto';
  });
  const finish = event => {
    if (!drag || (event.pointerId !== undefined && event.pointerId !== drag.pointerId)) return;
    const rect = D.canvasWrapper.getBoundingClientRect();
    S.mobileAvatarPosition = {
      side: rect.left + rect.width / 2 < window.innerWidth / 2 ? 'left' : 'right',
      y: Math.max(0.04, Math.min(0.72, rect.top / window.innerHeight)),
    };
    writeJsonPreference(POSITION_KEY, S.mobileAvatarPosition);
    drag = null;
    applyMobileAvatarPosition();
  };
  handle.addEventListener('pointerup', finish);
  handle.addEventListener('pointercancel', finish);
}
