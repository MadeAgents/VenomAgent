/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { isInsideDrop } from '../avatar/avatar-physics.js';
import { AvatarState } from '../avatar/avatar-state-machine.js';
import { getReplyForState, showAvatarDialogue } from '../../ui/shared/avatar-dialogue-view.js';
import { flushInteractionsImmediately, pushInteraction } from './interaction-outbox.js';
import { queuePokeInteraction } from './poke-controller.js';

const DRAG_START_FORCE = 12;
const DRAG_HIGH_FORCE = 38;

function dragForce(x, y) {
  return Math.sqrt(x * x + y * y);
}

function describeDrag(x, y) {
  const horizontal = Math.abs(x);
  const vertical = Math.abs(y);
  let direction;
  if (horizontal > vertical * 1.8) direction = x > 0 ? '往右' : '往左';
  else if (vertical > horizontal * 1.8) direction = y > 0 ? '往下' : '往上';
  else direction = `往${y > 0 ? '下' : '上'}${x > 0 ? '右' : '左'}`;
  const force = dragForce(x, y);
  const label = force >= DRAG_HIGH_FORCE ? '很大力' : force >= 24 ? '比较用力' : '轻轻';
  return `${direction}${label}拉`;
}

export function updatePointerInteraction() {
  if (S.isBursting) return;
  const centerX = S.CX + S.physics.offsetX;
  const centerY = S.CY + S.physics.offsetY;
  const dx = S.mouse.x - centerX;
  const dy = S.mouse.y - centerY;
  S.mouse.distanceToDrop = Math.sqrt(dx * dx + dy * dy);
  S.mouse.isOverDrop = S.mouse.isOverCanvas && isInsideDrop(S.mouse.x, S.mouse.y);
  S.mouse.swipeSpeed = Math.sqrt(
    (S.mouse.x - S.mouse.prevX) ** 2 + (S.mouse.y - S.mouse.prevY) ** 2,
  );
  S.physics.mouseAngle = Math.atan2(dy, dx);
  S.physics.mouseDist = S.mouse.distanceToDrop;
  S.mouse.hoverDuration = S.mouse.isOverDrop && !S.mouse.isPressed
    ? S.mouse.hoverDuration + 0.016
    : Math.max(0, S.mouse.hoverDuration - 0.04);
  S.mouse.pressDuration = S.mouse.isPressed && S.mouse.isOverDrop
    ? S.mouse.pressDuration + 0.016 : 0;

  const longPressThreshold = S.hasTouch ? 0.6 : 1.2;
  if (S.mouse.pressDuration > longPressThreshold && S.mouse.isPressed && S.mouse.isOverDrop) {
    pushInteraction('longPress', S.mouse.x, S.mouse.y, 'gentle');
    S.mouse.pressDuration = 0;
    if (S.hasTouch && navigator.vibrate) navigator.vibrate(15);
    flushInteractionsImmediately();
  }

  if (S.mouse.isPressed && S.mouse.isOverDrop) {
    S.physics.targetOffsetX = dx * 0.03;
    S.physics.targetOffsetY = dy * 0.03 + 6;
    const moveX = S.mouse.x - S.mouse.prevX;
    const moveY = S.mouse.y - S.mouse.prevY;
    if (Math.abs(moveX) < 60 && Math.abs(moveY) < 60) {
      S.physics.targetPushX = Math.max(
        -S.PUSH_LIMIT,
        Math.min(S.PUSH_LIMIT, S.physics.targetPushX + moveX * 0.55),
      );
      S.physics.targetPushY = Math.max(
        -S.PUSH_LIMIT,
        Math.min(S.PUSH_LIMIT, S.physics.targetPushY + moveY * 0.55),
      );
      S.physics.pushSource = 'drag';
      const force = dragForce(S.physics.targetPushX, S.physics.targetPushY);
      if (force > (S.mouse.maxDragForce || 0)) {
        S.mouse.maxDragForce = force;
        S.mouse.maxDragX = S.physics.targetPushX;
        S.mouse.maxDragY = S.physics.targetPushY;
      }
      const highDrag = force >= DRAG_HIGH_FORCE;
      if (force >= DRAG_START_FORCE && (!S.mouse.hasDragged || (highDrag && !S.mouse.highDragSent))) {
        S.mouse.hasDragged = true;
        S.mouse.highDragSent ||= highDrag;
        pushInteraction(
          'drag', S.mouse.x, S.mouse.y, highDrag ? 'high' : 'gentle',
          describeDrag(S.physics.targetPushX, S.physics.targetPushY),
        );
        showAvatarDialogue(getReplyForState('drag'));
        flushInteractionsImmediately();
      }
    }
  } else if (S.mouse.isOverDrop && S.mouse.hoverDuration > 0.25) {
    S.physics.targetOffsetX = dx * 0.03;
    S.physics.targetOffsetY = dy * 0.03;
  } else {
    S.physics.targetOffsetX = 0;
    S.physics.targetOffsetY = 0;
    if (S.physics.pushSource === 'drag') {
      S.physics.pushSource = 'idle';
      S.physics.targetPushX = 0;
      S.physics.targetPushY = 0;
    }
  }

  if (S.mouse.isPressed && S.mouse.isOverDrop && AvatarState.current !== 'PRESSED') {
    AvatarState.setState('PRESSED');
  }
  if (!S.mouse.isPressed && AvatarState.current === 'PRESSED') {
    if (S.mouse.hasDragged) {
      pushInteraction('release', S.mouse.x, S.mouse.y, 'gentle');
      AvatarState.setState('THINKING');
      showAvatarDialogue(getReplyForState('release'));
      flushInteractionsImmediately();
    } else if (S.mouse.clickCount >= 8) {
      queuePokeInteraction(S.mouse.x, S.mouse.y);
      S.mouse.clickCount = 0;
      AvatarState.setState('BURSTING');
    } else {
      queuePokeInteraction(S.mouse.x, S.mouse.y);
      AvatarState.setState('THINKING');
      showAvatarDialogue(getReplyForState(S.mouse.clickCount >= 2 ? 'doubleClick' : 'click'));
    }
  }
  if (!S.hasTouch && S.mouse.isOverDrop && !S.mouse.isPressed
    && AvatarState.current === 'IDLE' && S.mouse.hoverDuration > 0.8) {
    pushInteraction('hover', S.mouse.x, S.mouse.y, 'gentle');
    AvatarState.setState('TOUCHED');
    showAvatarDialogue(getReplyForState('hover'));
  }
}
