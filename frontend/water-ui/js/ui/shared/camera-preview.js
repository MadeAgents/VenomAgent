/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { isMobileLayout } from '../../core/layout-resolver.js';
import { D } from '../dom-registry.js';
import { mobileCameraEnabled, cameraTimeout } from '../../services/mobile-camera.js';

const MAX_CAPTURE_SURFACES = 2;
const captureSurfaces = [];

export function usesBrowserCamera(videoSource = S.videoSource) {
  return videoSource === 'browser' || videoSource === 'wonderbot' || videoSource === 'robot-mobile';
}

function createCaptureSurface(width, height) {
  if (typeof OffscreenCanvas === 'function') {
    const canvas = new OffscreenCanvas(width, height);
    return { canvas, context: canvas.getContext('2d'), busy: false, offscreen: true };
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return { canvas, context: canvas.getContext('2d'), busy: false, offscreen: false };
}

function acquireCaptureSurface(width, height) {
  let surface = captureSurfaces.find(candidate => !candidate.busy);
  if (!surface && captureSurfaces.length < MAX_CAPTURE_SURFACES) {
    surface = createCaptureSurface(width, height);
    captureSurfaces.push(surface);
  }
  if (!surface?.context) return null;
  surface.busy = true;
  if (surface.canvas.width !== width) surface.canvas.width = width;
  if (surface.canvas.height !== height) surface.canvas.height = height;
  return surface;
}

function encodeJpeg(surface) {
  if (surface.offscreen) {
    return surface.canvas.convertToBlob({ type: 'image/jpeg', quality: 0.8 });
  }
  return new Promise(resolve => surface.canvas.toBlob(resolve, 'image/jpeg', 0.8));
}

export async function bindCameraPreviewStream(stream) {
  if (mobileCameraEnabled()) {
    const video = D.camVideo;
    const preview = new MediaStream(stream.getVideoTracks());
    video.srcObject = preview;
    video.muted = true;
    video.playsInline = true;
    video.classList.add('active');
    try {
      await cameraTimeout(() => video.play());
    } catch (error) {
      if (video.srcObject === preview) {
        video.srcObject = null;
        video.classList.remove('active');
      }
      throw error;
    }
    if (video.srcObject !== preview) return;
    if (D.camVideoBackdrop) {
      D.camVideoBackdrop.srcObject = preview;
      D.camVideoBackdrop.classList.add('active');
      D.camVideoBackdrop.play().catch(() => {});
    }
    return;
  }
  D.camVideo.srcObject = null;
  D.camVideo.srcObject = stream;
  if (D.camVideoBackdrop) {
    const showBackdrop = Boolean(stream) && isMobileLayout();
    D.camVideoBackdrop.srcObject = null;
    D.camVideoBackdrop.srcObject = showBackdrop ? stream : null;
    D.camVideoBackdrop.classList.toggle('active', showBackdrop);
    if (showBackdrop) D.camVideoBackdrop.play().catch(() => {});
  }
  await D.camVideo.play();
}

export function clearCameraPreviewStream() {
  D.camVideo.srcObject = null;
  if (D.camVideoBackdrop) {
    D.camVideoBackdrop.classList.remove('active');
    D.camVideoBackdrop.srcObject = null;
  }
}

export async function capturePreviewFrame() {
  if (!usesBrowserCamera() || !S.cameraReady || D.camVideo.readyState < 2) return null;
  const width = D.camVideo.videoWidth;
  const height = D.camVideo.videoHeight;
  if (!width || !height) return null;
  const surface = acquireCaptureSurface(width, height);
  if (!surface) return null;
  try {
    surface.context.drawImage(D.camVideo, 0, 0, width, height);
    const blob = await encodeJpeg(surface);
    if (!blob) return null;
    return await new Promise(resolve => {
      const reader = new FileReader();
      reader.onloadend = () => resolve(typeof reader.result === 'string' ? reader.result : null);
      reader.onerror = () => resolve(null);
      reader.readAsDataURL(blob);
    });
  } finally {
    surface.busy = false;
  }
}
