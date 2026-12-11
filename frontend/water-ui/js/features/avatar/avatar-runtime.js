/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { AvatarState } from './avatar-state-machine.js';
import { updateBurstParticles, updatePhysics } from './avatar-physics.js';
import { renderAvatar, updateEyeState } from './avatar-renderer.js';

let frameCallback = null;

function frame(timestamp) {
  let dt = (timestamp - S.lastTime) / 1000;
  if (dt <= 0) dt = 0.016;
  if (dt > 0.15) dt = 0.15;
  S.lastTime = timestamp;
  if (!S.mouse.isOverCanvas && !S.mouse.isPressed) {
    S.mouse.hoverDuration = Math.max(0, S.mouse.hoverDuration - dt * 1.8);
  }
  updatePhysics(dt);
  updateBurstParticles(dt);
  updateEyeState(dt, AvatarState.current);
  AvatarState.update(dt);
  renderAvatar();
  frameCallback?.(dt);
  requestAnimationFrame(frame);
}

export function startAvatarRuntime({ onFrame } = {}) {
  frameCallback = onFrame || null;
  requestAnimationFrame(frame);
}
