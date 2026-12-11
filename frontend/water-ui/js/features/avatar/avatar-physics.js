/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';

const DENT_SIGMA = 0.45;
const DENT_MAX_DEPTH = 38;
const DENT_REACH = 115;
const SQUEEZE_PRESS = 0.22;
const SQUEEZE_HOVER = 0.08;
const RADIAL_STIFF = 0.38;
const RADIAL_DAMP = 0.62;
const IDLE_FLUID_WAVE_SCALE = 0.35;
const IDLE_FLUID_DENT_DEPTH = 3.5;
const IDLE_FLUID_SQUEEZE = 0.015;
const WANDER_FORCE = 1.4;
const WANDER_RADIUS = 105;

export function springUpdate(current, target, velocity, stiffness, damping, dt) {
  const force = (target - current) * stiffness;
  const nextVelocity = velocity + (force - velocity * damping) * dt * 50;
  return { value: current + nextVelocity * dt * 50, velocity: nextVelocity };
}

export function initRadialPoints() {
  S.radialPoints = Array.from({ length: S.RADIAL_N }, () => ({
    r: S.RADIAL_BASE_R,
    targetR: S.RADIAL_BASE_R,
    vel: 0,
  }));
}

function angleDiff(first, second) {
  let difference = first - second;
  while (difference > Math.PI) difference -= Math.PI * 2;
  while (difference < -Math.PI) difference += Math.PI * 2;
  return difference;
}

function updateRadialPhysics(dt) {
  const points = S.radialPoints;
  if (points.length === 0) return;
  const mouseAngle = S.physics.mouseAngle;
  const mouseDistance = S.physics.mouseDist;
  const isOver = S.mouse.isOverDrop;
  const isPressed = S.mouse.isPressed && isOver;
  const isHovering = isOver && S.mouse.hoverDuration > 0.2;
  const mouseActive = isOver && !S.isBursting;
  const fluidActive = S.fluidAnimEnabled && !mouseActive && !S.isBursting;
  const breathePhase = S.physics.breathePhase;
  let wanderAngle = breathePhase * 0.9 + Math.sin(breathePhase * 0.37) * 1.5;
  const wanderDistance = 55 + Math.cos(breathePhase * 0.51) * 18;

  if (fluidActive && S.gyroEnabled) {
    const gyroX = Math.max(-45, Math.min(45, S.gyroGamma)) / 45;
    const gyroY = Math.max(-45, Math.min(45, S.gyroBeta)) / 45;
    const strength = Math.min(1, Math.sqrt(gyroX * gyroX + gyroY * gyroY));
    if (strength > 0.08) {
      const tiltAngle = Math.atan2(-gyroY, -gyroX);
      const blend = strength * 0.75;
      wanderAngle = wanderAngle * (1 - blend) + tiltAngle * blend;
    }
  }

  for (let index = 0; index < points.length; index++) {
    const theta = (index / points.length) * Math.PI * 2;
    let target = S.RADIAL_BASE_R * (S.isBursting ? 0.7 : 1);
    if (mouseActive && mouseDistance < DENT_REACH) {
      const delta = angleDiff(theta, mouseAngle);
      const weight = Math.exp(-(delta * delta) / (2 * DENT_SIGMA * DENT_SIGMA));
      target -= DENT_MAX_DEPTH * (1 - Math.min(mouseDistance / DENT_REACH, 1)) * weight;
    }
    if (fluidActive) {
      const waves = 5.5 * Math.sin(theta * 2 + breathePhase * 1.3)
        + 4 * Math.cos(theta * 3 - breathePhase * 1.7 + 0.8)
        + 3.5 * Math.sin(theta * 5 + breathePhase * 2.1 + 1.2)
        + 2.5 * Math.cos(theta * 7 - breathePhase * 2.9 + 2.5)
        + 2 * Math.sin(theta * 11 + breathePhase * 1.1);
      target += waves * IDLE_FLUID_WAVE_SCALE;
      const wanderDelta = angleDiff(theta, wanderAngle);
      const wanderWeight = Math.exp(-(wanderDelta * wanderDelta) / (2 * 0.58 * 0.58));
      target -= IDLE_FLUID_DENT_DEPTH
        * (1 - Math.min(wanderDistance / DENT_REACH, 1)) * wanderWeight;
    }
    if (!S.isBursting && (isPressed || isHovering)) {
      const squeeze = isPressed ? SQUEEZE_PRESS : SQUEEZE_HOVER;
      target += S.RADIAL_BASE_R * squeeze * Math.cos(2 * (theta - mouseAngle));
    }
    if (fluidActive) {
      target += S.RADIAL_BASE_R * IDLE_FLUID_SQUEEZE * Math.cos(2 * (theta - wanderAngle));
    }
    const point = points[index];
    const next = springUpdate(point.r, target, point.vel, RADIAL_STIFF, RADIAL_DAMP, dt);
    point.r = next.value;
    point.vel = next.velocity;
    point.targetR = target;
  }
}

export function updatePhysics(dt) {
  const clampedDt = Math.min(dt, 0.12);
  S.physics.offsetX -= S.physics.pushX;
  S.physics.offsetY -= S.physics.pushY;
  const fields = [
    ['scaleX', 'targetScaleX', 'velScaleX', 0.32, 0.7],
    ['scaleY', 'targetScaleY', 'velScaleY', 0.35, 0.68],
    ['shearX', 'targetShearX', 'velShearX', 0.28, 0.72],
    ['offsetX', 'targetOffsetX', 'velOffsetX', 0.22, 0.7],
    ['offsetY', 'targetOffsetY', 'velOffsetY', 0.22, 0.7],
  ];
  for (const [valueKey, targetKey, velocityKey, stiffness, damping] of fields) {
    const next = springUpdate(
      S.physics[valueKey], S.physics[targetKey], S.physics[velocityKey],
      stiffness, damping, clampedDt,
    );
    S.physics[valueKey] = next.value;
    S.physics[velocityKey] = next.velocity;
  }
  const pushStiffness = S.physics.pushSource === 'gyro' ? 0.35
    : S.physics.pushSource === 'drag' ? 0.07 : 0.22;
  const pushDamping = S.physics.pushSource === 'gyro' ? 0.65
    : S.physics.pushSource === 'drag' ? 0.22 : 0.35;
  for (const axis of ['X', 'Y']) {
    const next = springUpdate(
      S.physics[`push${axis}`], S.physics[`targetPush${axis}`],
      S.physics[`velPush${axis}`], pushStiffness, pushDamping, clampedDt,
    );
    S.physics[`push${axis}`] = next.value;
    S.physics[`velPush${axis}`] = next.velocity;
  }
  S.physics.offsetX += S.physics.pushX;
  S.physics.offsetY += S.physics.pushY;
  updateRadialPhysics(clampedDt);
  S.physics.breathePhase += 0.05 * clampedDt * 50;
}

export function triggerBurst() {
  S.isBursting = true;
  S.burstTimer = 0;
  S.burstParticles = [];
  const count = 22 + Math.floor(Math.random() * 14);
  const centerX = S.CX + S.physics.offsetX;
  const centerY = S.CY + S.physics.offsetY;
  for (let index = 0; index < count; index++) {
    const angle = Math.random() * Math.PI * 2;
    const speed = 3.5 + Math.random() * 7;
    S.burstParticles.push({
      x: centerX,
      y: centerY,
      vx: Math.cos(angle) * speed,
      vy: Math.sin(angle) * speed,
      radius: 4 + Math.random() * 12,
      mass: 0.6 + Math.random() * 1.2,
    });
  }
  S.physics.velScaleX = -0.18;
  S.physics.velScaleY = -0.18;
  S.physics.targetScaleX = 0.7;
  S.physics.targetScaleY = 0.7;
}

export function updateBurstParticles(dt) {
  if (!S.isBursting && S.burstParticles.length === 0) return;
  S.burstTimer += dt;
  const centerX = S.CX + S.physics.offsetX;
  const centerY = S.CY + S.physics.offsetY;
  const wandering = S.burstTimer < S.BURST_MIN_DURATION;
  for (let index = S.burstParticles.length - 1; index >= 0; index--) {
    const particle = S.burstParticles[index];
    const dx = centerX - particle.x;
    const dy = centerY - particle.y;
    const distance = Math.sqrt(dx * dx + dy * dy) || 1;
    if (wandering) {
      particle.vx += (Math.random() - 0.5) * WANDER_FORCE * dt * 30;
      particle.vy += (Math.random() - 0.5) * WANDER_FORCE * dt * 30;
      if (distance > WANDER_RADIUS) {
        particle.vx += (dx / distance) * 1.5 * dt * 30;
        particle.vy += (dy / distance) * 1.5 * dt * 30;
      }
    } else {
      particle.vx += (dx / distance) * S.BURST_ATTRACT * dt * 30;
      particle.vy += (dy / distance) * S.BURST_ATTRACT * dt * 30;
      if (distance < 8 && Math.abs(particle.vx) < 0.6 && Math.abs(particle.vy) < 0.6) {
        S.burstParticles.splice(index, 1);
      }
    }
    particle.vx *= S.BURST_DAMPING;
    particle.vy *= S.BURST_DAMPING;
    particle.x += particle.vx * dt * 30;
    particle.y += particle.vy * dt * 30;
  }
  if (!wandering && S.burstParticles.length === 0) {
    S.isBursting = false;
    S.physics.targetScaleX = 1;
    S.physics.targetScaleY = 1;
  }
}

export function isInsideDrop(x, y) {
  const centerX = S.CX + S.physics.offsetX;
  const centerY = S.CY + S.physics.offsetY;
  const radius = (S.isBursting ? 130 : 98) * Math.min(S.physics.scaleX, S.physics.scaleY);
  return Math.sqrt((x - centerX) ** 2 + (y - centerY) ** 2) <= radius;
}
