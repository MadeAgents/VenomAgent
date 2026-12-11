/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { D } from '../../ui/dom-registry.js';

const AVATAR_THEMES = {
  classic: {
    body: ['#2a2a2a', '#111111', '#050505'],
    outline: 'rgba(255,255,255,0.08)',
    highlight: ['rgba(255,255,255,0.35)', 'rgba(220,220,220,0.08)', 'rgba(180,180,180,0)'],
    particle: '#111111',
    particleHighlight: '#444444',
    eyeStyle: 'sharp',
  },
  sunny: {
    body: ['#fff4a8', '#f7d85c', '#dfa91f'],
    outline: 'rgba(130,90,10,0.18)',
    highlight: ['rgba(255,255,255,0.62)', 'rgba(255,246,180,0.22)', 'rgba(255,226,90,0)'],
    particle: '#f5d65d',
    particleHighlight: '#fff4bd',
    eyeStyle: 'round',
  },
  littleO: {
    body: ['#eaffd8', '#b9ef91', '#74c965'],
    outline: 'rgba(58,126,48,0.18)',
    highlight: ['rgba(255,255,255,0.68)', 'rgba(225,255,202,0.28)', 'rgba(154,232,126,0)'],
    particle: '#a8e984',
    particleHighlight: '#efffe3',
    eyeStyle: 'round',
  },
};

function avatarTheme() {
  return AVATAR_THEMES[S.avatarVariant] || AVATAR_THEMES.classic;
}

function drawWaterDrop() {
  const centerX = S.CX + S.physics.offsetX;
  const centerY = S.CY + S.physics.offsetY;
  const points = S.radialPoints;
  const theme = avatarTheme();
  const radius = S.RADIAL_BASE_R;
  D.ctx.save();
  D.ctx.translate(centerX, centerY);
  D.ctx.scale(S.physics.scaleX, S.physics.scaleY);
  D.ctx.beginPath();
  if (points.length === 0) {
    D.ctx.arc(0, 0, radius, 0, Math.PI * 2);
  } else {
    for (let index = 0; index < points.length; index++) {
      const angle = (index / points.length) * Math.PI * 2;
      const x = Math.cos(angle) * points[index].r;
      const y = Math.sin(angle) * points[index].r;
      if (index === 0) D.ctx.moveTo(x, y);
      else D.ctx.lineTo(x, y);
    }
    D.ctx.closePath();
  }
  const body = D.ctx.createRadialGradient(
    -radius * 0.25, -radius * 0.3, radius * 0.15, 0, 0, radius * 1.1,
  );
  body.addColorStop(0, theme.body[0]);
  body.addColorStop(0.65, theme.body[1]);
  body.addColorStop(1, theme.body[2]);
  D.ctx.fillStyle = body;
  D.ctx.fill();
  D.ctx.strokeStyle = theme.outline;
  D.ctx.lineWidth = 1.8;
  D.ctx.stroke();

  const highlightX = -radius * 0.32;
  const highlightY = -radius * 0.4;
  D.ctx.beginPath();
  D.ctx.ellipse(highlightX, highlightY, radius * 0.28, radius * 0.18, -0.3, 0, Math.PI * 2);
  const highlight = D.ctx.createRadialGradient(
    highlightX, highlightY, radius * 0.02,
    highlightX, highlightY, radius * 0.28,
  );
  highlight.addColorStop(0, theme.highlight[0]);
  highlight.addColorStop(0.7, theme.highlight[1]);
  highlight.addColorStop(1, theme.highlight[2]);
  D.ctx.fillStyle = highlight;
  D.ctx.fill();
  D.ctx.restore();
}

export function updateEyeState(dt, stateName) {
  const eye = S.eye;
  const idle = stateName === 'IDLE'
    && !S.mouse.isOverCanvas && !S.mouse.isPressed && !S.isBursting;
  if (idle) {
    eye.wanderTimer -= dt;
    if (eye.wanderTimer <= 0) {
      const angle = Math.random() * Math.PI * 2;
      const distance = 2 + Math.random() * 4;
      eye.targetLookX = Math.cos(angle) * distance;
      eye.targetLookY = Math.sin(angle) * distance * 0.65;
      eye.wanderTimer = 1.2 + Math.random() * 1.8;
    }
  } else {
    eye.targetLookX = 0;
    eye.targetLookY = 0;
    eye.wanderTimer = Math.min(eye.wanderTimer, 0.6);
  }
  const ease = Math.min(1, dt * 3.2);
  eye.lookX += (eye.targetLookX - eye.lookX) * ease;
  eye.lookY += (eye.targetLookY - eye.lookY) * ease;
}

function drawSingleEye(side) {
  const theme = avatarTheme();
  const gap = theme.eyeStyle === 'round' ? 36 : 40;
  D.ctx.save();
  D.ctx.translate(side === 'L' ? -gap : gap, -14);
  if (theme.eyeStyle !== 'round') D.ctx.rotate(side === 'L' ? 0.32 : -0.32);
  D.ctx.beginPath();
  if (theme.eyeStyle === 'round') {
    D.ctx.ellipse(0, 0, 23, 20, 0, 0, Math.PI * 2);
  } else {
    D.ctx.moveTo(-26, 0);
    D.ctx.lineTo(26, 0);
    D.ctx.ellipse(0, 0, 26, 22, 0, Math.PI, 0, true);
    D.ctx.closePath();
  }
  D.ctx.fillStyle = '#ffffff';
  D.ctx.fill();
  D.ctx.strokeStyle = theme.eyeStyle === 'round'
    ? 'rgba(122,78,12,0.22)' : 'rgba(0,0,0,0.22)';
  D.ctx.lineWidth = theme.eyeStyle === 'round' ? 1.4 : 1.6;
  D.ctx.stroke();
  D.ctx.save();
  D.ctx.clip();
  D.ctx.beginPath();
  D.ctx.ellipse(
    S.eye.lookX,
    (theme.eyeStyle === 'round' ? 2 : 3) + S.eye.lookY,
    theme.eyeStyle === 'round' ? 8.7 : 6.5,
    theme.eyeStyle === 'round' ? 7.8 : 7.5,
    0, 0, Math.PI * 2,
  );
  D.ctx.fillStyle = '#111111';
  D.ctx.fill();
  D.ctx.beginPath();
  D.ctx.arc(S.eye.lookX - 2.2, S.eye.lookY - 0.3, 1.9, 0, Math.PI * 2);
  D.ctx.fillStyle = 'rgba(255,255,255,0.78)';
  D.ctx.fill();
  D.ctx.restore();
  D.ctx.restore();
}

function drawEyes() {
  D.ctx.save();
  D.ctx.translate(S.CX + S.physics.offsetX, S.CY + S.physics.offsetY);
  D.ctx.scale(S.physics.scaleX, S.physics.scaleY);
  drawSingleEye('L');
  drawSingleEye('R');
  D.ctx.restore();
}

function drawBurstParticles() {
  const theme = avatarTheme();
  for (const particle of S.burstParticles) {
    D.ctx.beginPath();
    D.ctx.arc(particle.x, particle.y, particle.radius, 0, Math.PI * 2);
    D.ctx.fillStyle = theme.particle;
    D.ctx.fill();
    D.ctx.beginPath();
    D.ctx.arc(
      particle.x - particle.radius * 0.25,
      particle.y - particle.radius * 0.25,
      particle.radius * 0.3,
      0,
      Math.PI * 2,
    );
    D.ctx.fillStyle = theme.particleHighlight;
    D.ctx.fill();
  }
}

export function renderAvatar() {
  D.ctx.clearRect(0, 0, S.SIZE, S.SIZE);
  D.ctx.fillStyle = '#ffffff';
  D.ctx.fillRect(0, 0, S.SIZE, S.SIZE);
  drawBurstParticles();
  if (!S.isBursting) {
    drawWaterDrop();
    drawEyes();
  }
}
