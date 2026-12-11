/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { D } from '../../ui/dom-registry.js';

function computeSize() {
  const headerEstimate = 200;
  const maxWidth = Math.min(340, window.innerWidth * 0.82);
  const maxHeight = Math.min(340, (window.innerHeight - headerEstimate) * 0.52);
  return Math.floor(Math.max(220, Math.min(maxWidth, maxHeight)));
}

function applyCanvasSize() {
  D.canvas.width = S.SIZE * S.dpr;
  D.canvas.height = S.SIZE * S.dpr;
  D.canvas.style.width = `${S.SIZE}px`;
  D.canvas.style.height = `${S.SIZE}px`;
  D.canvasWrapper.style.width = `${S.SIZE}px`;
  D.canvasWrapper.style.height = `${S.SIZE}px`;
}

export function initAvatarStage() {
  S.SIZE = computeSize();
  S.CX = S.SIZE / 2;
  S.CY = S.SIZE / 2;
  applyCanvasSize();
  D.ctx.scale(S.dpr, S.dpr);
}

export function recalcAvatarStage() {
  const newSize = computeSize();
  if (newSize === S.SIZE) return;
  S.SIZE = newSize;
  S.CX = S.SIZE / 2;
  S.CY = S.SIZE / 2;
  applyCanvasSize();
  D.ctx.setTransform(1, 0, 0, 1, 0, 0);
  D.ctx.scale(S.dpr, S.dpr);
}
