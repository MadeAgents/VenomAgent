/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { D } from '../../ui/dom-registry.js';

const FACE_COLORS = {
  confirmed: '#34d399',
  candidate: '#f59e0b',
  unknown: '#60a5fa',
  conflict: '#ef4444',
  error: '#a0a0a0',
};

export function renderFaceOverlay() {
  const canvas = D.faceOverlayCanvas;
  const context = D.faceOverlayCtx;
  const video = D.camVideo;
  if (!canvas || !context || !video) return;
  const parentRect = canvas.parentElement?.getBoundingClientRect();
  if (!parentRect || parentRect.width <= 0 || parentRect.height <= 0) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(parentRect.width * dpr));
  const height = Math.max(1, Math.round(parentRect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  canvas.style.width = `${parentRect.width}px`;
  canvas.style.height = `${parentRect.height}px`;
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, parentRect.width, parentRect.height);

  const mediaReady = video.readyState >= 2;
  if (!S.cameraReady || !mediaReady) return;

  const videoRect = video.getBoundingClientRect();
  const offsetX = videoRect.left - parentRect.left;
  const offsetY = videoRect.top - parentRect.top;
  const now = performance.now();
  if (now - (S.faceOverlayTs || 0) > 1800) {
    S.faceOverlayFaces = [];
  }
  const faces = Array.isArray(S.faceOverlayFaces) ? S.faceOverlayFaces : [];
  if (faces.length) {
    const sourceWidth = Number(S.faceOverlayImageSize?.[0])
      || video.videoWidth || video.naturalWidth || 1;
    const sourceHeight = Number(S.faceOverlayImageSize?.[1])
      || video.videoHeight || video.naturalHeight || 1;
    const scale = Math.min(videoRect.width / sourceWidth, videoRect.height / sourceHeight);
    const padX = offsetX + (videoRect.width - sourceWidth * scale) / 2;
    const padY = offsetY + (videoRect.height - sourceHeight * scale) / 2;

    for (const face of faces) {
      const box = Array.isArray(face.bbox) ? face.bbox.map(Number) : [];
      if (box.length < 4 || box.some(value => !Number.isFinite(value))) continue;
      const x = padX + box[0] * scale;
      const y = padY + box[1] * scale;
      const faceWidth = Math.max(1, (box[2] - box[0]) * scale);
      const faceHeight = Math.max(1, (box[3] - box[1]) * scale);
      const status = String(face.identity_status || '');
      const color = FACE_COLORS[status] || FACE_COLORS.unknown;
      const labelText = faceIdentityLabel(face);

      context.strokeStyle = color;
      context.lineWidth = 2;
      context.strokeRect(x, y, faceWidth, faceHeight);
      context.font = '12px system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      context.textBaseline = 'top';
      const labelWidth = Math.min(
        context.measureText(labelText).width + 10,
        Math.max(40, videoRect.width - 8),
      );
      const labelX = Math.max(offsetX + 4, Math.min(x, offsetX + videoRect.width - labelWidth - 4));
      const labelY = Math.max(offsetY + 4, y - 20);
      context.fillStyle = 'rgba(0, 0, 0, 0.68)';
      context.fillRect(labelX, labelY, labelWidth, 18);
      context.fillStyle = color;
      context.fillText(labelText, labelX + 5, labelY + 3, labelWidth - 10);
    }
  }
  drawVlOverlay(context, videoRect, offsetX, offsetY, now);
}

function faceIdentityLabel(face) {
  const displayName = String(face.display_name || '').trim();
  const track = face.track_id == null ? '' : ` · track ${face.track_id}`;
  if (face.identity_status === 'conflict') {
    return `身份待核查${track}`;
  }
  const name = /^(visitor|unknown|访客|陌生人|待确认)(\s|$)/i.test(displayName)
    ? '' : displayName;
  if (face.identity_status === 'candidate') {
    return name ? `${name} · 待确认${track}` : `身份待确认${track}`;
  }
  if (face.identity_status !== 'confirmed') {
    return `未识别${track}`;
  }
  return name || `已识别访客${track}`;
}

function drawVlOverlay(context, videoRect, offsetX, offsetY, now) {
  const overlay = S.vlOverlay;
  if (!overlay || now - (S.vlOverlayTs || 0) > 4000) return;
  const rawBox = (Array.isArray(overlay.bbox_1000) && overlay.bbox_1000.length >= 4)
    ? overlay.bbox_1000.map(Number)
    : (Array.isArray(overlay.bbox) ? overlay.bbox.map(Number) : []);
  const aimX = Number.isFinite(Number(overlay.aim_x)) ? Number(overlay.aim_x) : -0.08;
  const aimPx = offsetX + (0.5 + aimX) * videoRect.width;
  context.save();
  context.strokeStyle = 'rgba(80, 255, 160, 0.85)';
  context.setLineDash([6, 5]);
  context.lineWidth = 1.5;
  context.beginPath();
  context.moveTo(aimPx, offsetY);
  context.lineTo(aimPx, offsetY + videoRect.height);
  context.stroke();
  context.setLineDash([]);
  if (rawBox.length >= 4 && rawBox.every(Number.isFinite)) {
    const peak = Math.max(...rawBox.map((value) => Math.abs(value)));
    const frac = peak > 1.5 ? rawBox.map((value) => value / 1000) : rawBox;
    if ((frac[2] - frac[0]) > 0.004) {
    const x = offsetX + frac[0] * videoRect.width;
    const y = offsetY + frac[1] * videoRect.height;
    const width = Math.max(2, (frac[2] - frac[0]) * videoRect.width);
    const height = Math.max(2, (frac[3] - frac[1]) * videoRect.height);
    context.strokeStyle = '#ff4fd8';
    context.lineWidth = 3;
    context.strokeRect(x, y, width, height);
    const label = `${overlay.target || 'VL'} ${(Number(overlay.confidence || 0) * 100).toFixed(0)}%`;
    context.font = '12px system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    context.textBaseline = 'top';
    const labelWidth = Math.min(context.measureText(label).width + 10, videoRect.width - 8);
    const labelX = Math.max(offsetX + 4, Math.min(x, offsetX + videoRect.width - labelWidth - 4));
    const labelY = Math.max(offsetY + 4, y - 20);
    context.fillStyle = 'rgba(90, 0, 70, 0.78)';
    context.fillRect(labelX, labelY, labelWidth, 18);
    context.fillStyle = '#ffb3ec';
    context.fillText(label, labelX + 5, labelY + 3, labelWidth - 10);
    }
  }
  context.restore();
}
