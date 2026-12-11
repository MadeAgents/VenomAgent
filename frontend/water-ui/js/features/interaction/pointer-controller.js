/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { D } from '../../ui/dom-registry.js';
import { isInsideDrop } from '../avatar/avatar-physics.js';
import { AvatarState } from '../avatar/avatar-state-machine.js';
import { updatePointerInteraction } from './gesture-controller.js';

function getCanvasPosition(event) {
  const rectangle = D.canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rectangle.left) * (S.SIZE / rectangle.width),
    y: (event.clientY - rectangle.top) * (S.SIZE / rectangle.height),
  };
}

function resetGestureTracking() {
  S.mouse.pressDuration = 0;
  S.mouse.hasDragged = false;
  S.mouse.highDragSent = false;
  S.mouse.maxDragForce = 0;
  S.mouse.maxDragX = 0;
  S.mouse.maxDragY = 0;
}

function beginPress(position, interval) {
  S.mouse.x = position.x;
  S.mouse.y = position.y;
  S.mouse.isPressed = true;
  S.mouse.isOverDrop = isInsideDrop(position.x, position.y);
  const now = performance.now() / 1000;
  S.mouse.clickCount = now - S.mouse.lastClickTime < interval ? S.mouse.clickCount + 1 : 1;
  S.mouse.lastClickTime = now;
  resetGestureTracking();
  updatePointerInteraction();
}

function endPress({ touch = false } = {}) {
  if (!S.mouse.isPressed) return;
  S.mouse.isPressed = false;
  if (touch) {
    S.mouse.isOverCanvas = false;
    S.mouse.isOverDrop = false;
    S.mouse.hoverDuration = 0;
  }
  S.physics.targetScaleX = 1;
  S.physics.targetScaleY = 1;
  S.physics.targetPushX = 0;
  S.physics.targetPushY = 0;
  S.physics.velScaleX = touch ? -0.05 : -0.06;
  S.physics.velScaleY = touch ? 0.07 : 0.08;
  updatePointerInteraction();
}

export function initPointerController() {
  D.canvasWrapper.addEventListener('mousemove', event => {
    const position = getCanvasPosition(event);
    S.mouse.prevX = S.mouse.x;
    S.mouse.prevY = S.mouse.y;
    S.mouse.x = position.x;
    S.mouse.y = position.y;
    S.mouse.isOverCanvas = true;
    updatePointerInteraction();
  });
  D.canvasWrapper.addEventListener('mouseenter', () => { S.mouse.isOverCanvas = true; });
  D.canvasWrapper.addEventListener('mouseleave', () => {
    S.mouse.isOverCanvas = false;
    S.mouse.isOverDrop = false;
    S.mouse.isPressed = false;
    S.mouse.hoverDuration = 0;
    resetGestureTracking();
    Object.assign(S.physics, {
      targetScaleX: 1,
      targetScaleY: 1,
      targetShearX: 0,
      targetOffsetX: 0,
      targetOffsetY: 0,
      targetPushX: 0,
      targetPushY: 0,
    });
    if (AvatarState.current === 'TOUCHED') AvatarState.setState('IDLE');
  });
  D.canvasWrapper.addEventListener('mousedown', event => {
    beginPress(getCanvasPosition(event), S.hasTouch ? 0.5 : 0.4);
  });
  window.addEventListener('mouseup', () => endPress());

  D.canvasWrapper.addEventListener('touchmove', event => {
    event.preventDefault();
    const position = getCanvasPosition(event.touches[0]);
    S.mouse.prevX = S.mouse.x;
    S.mouse.prevY = S.mouse.y;
    S.mouse.x = position.x;
    S.mouse.y = position.y;
    S.mouse.isOverCanvas = true;
    S.mouse.isOverDrop = isInsideDrop(position.x, position.y);
    updatePointerInteraction();
  }, { passive: false });
  D.canvasWrapper.addEventListener('touchstart', event => {
    event.preventDefault();
    beginPress(getCanvasPosition(event.touches[0]), 0.5);
  }, { passive: false });
  D.canvasWrapper.addEventListener('touchend', () => endPress({ touch: true }));
}
