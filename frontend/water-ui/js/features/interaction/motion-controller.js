/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { triggerBurst } from '../avatar/avatar-physics.js';
import { flushInteractionsImmediately, pushInteraction } from './interaction-outbox.js';

const GRAVITY_ALPHA = 0.9;
export const SHAKE_DEAD_ZONE = 9.0;
const PUSH_GAIN = 4;
const VELOCITY_KICK = 1.5;
const STRONG_SHAKE = 15;
const HARD_SHAKE = 28;
const SHAKE_COOLDOWN = 1.5;
const SWAY_THROTTLE = 0.4;
let lastSwayTime = 0;

function describeSway(magnitude) {
  if (magnitude >= STRONG_SHAKE) return '强烈晃动了你';
  if (magnitude >= SHAKE_DEAD_ZONE) return '明显晃动了你';
  return '轻轻晃动了你';
}

export function applyDeviceMotion(accelerationX, accelerationY, accelerationZ, nowSeconds) {
  if (S.embodimentIdentity === 'robot-mobile') return;
  if (S.gravityX === 0 && S.gravityY === 0 && S.gravityZ === 0) {
    S.gravityX = accelerationX;
    S.gravityY = accelerationY;
    S.gravityZ = accelerationZ;
  } else {
    S.gravityX = GRAVITY_ALPHA * S.gravityX + (1 - GRAVITY_ALPHA) * accelerationX;
    S.gravityY = GRAVITY_ALPHA * S.gravityY + (1 - GRAVITY_ALPHA) * accelerationY;
    S.gravityZ = GRAVITY_ALPHA * S.gravityZ + (1 - GRAVITY_ALPHA) * accelerationZ;
  }
  const linearX = accelerationX - S.gravityX;
  const linearY = accelerationY - S.gravityY;
  const linearZ = accelerationZ - S.gravityZ;
  const magnitude = Math.sqrt(linearX ** 2 + linearY ** 2 + linearZ ** 2);

  if (magnitude > SHAKE_DEAD_ZONE && !S.isBursting) {
    S.physics.targetPushX = Math.max(-S.PUSH_LIMIT, Math.min(S.PUSH_LIMIT, -linearX * PUSH_GAIN));
    S.physics.targetPushY = Math.max(-S.PUSH_LIMIT, Math.min(S.PUSH_LIMIT, linearY * PUSH_GAIN));
    S.physics.velPushX += -linearX * VELOCITY_KICK;
    S.physics.velPushY += linearY * VELOCITY_KICK;
    S.physics.pushSource = 'gyro';
    if (nowSeconds - lastSwayTime > SWAY_THROTTLE) {
      lastSwayTime = nowSeconds;
      const centerX = S.CX + S.physics.offsetX;
      const centerY = S.CY + S.physics.offsetY;
      pushInteraction(
        'sway', centerX, centerY,
        magnitude >= STRONG_SHAKE ? 'high' : 'gentle',
        describeSway(magnitude),
      );
      flushInteractionsImmediately();
    }
  } else if (!S.isBursting && S.physics.pushSource !== 'drag') {
    S.physics.targetPushX = 0;
    S.physics.targetPushY = 0;
    if (S.physics.pushSource === 'gyro') S.physics.pushSource = 'idle';
  }

  if (magnitude > HARD_SHAKE && nowSeconds - S.lastShakeTime > SHAKE_COOLDOWN) {
    S.lastShakeTime = nowSeconds;
    const centerX = S.CX + S.physics.offsetX;
    const centerY = S.CY + S.physics.offsetY;
    pushInteraction('burst', centerX, centerY, 'high', '大力摇晃把你弄碎了');
    flushInteractionsImmediately();
    triggerBurst();
    if (navigator.vibrate) navigator.vibrate(30);
  }
}
