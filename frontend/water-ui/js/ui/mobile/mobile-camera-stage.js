/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { switchCamera, updateSwitchCameraButton } from '../../features/media/camera-controller.js';
import { isMobileLayout } from '../../core/layout-resolver.js';
import { unlockPlayback } from '../../services/audio-playback.js';
import { D } from '../dom-registry.js';
import { setSettingsOpen } from '../shared/settings-panel.js';
import { applyMobileAvatarPosition, clearMobileAvatarPositionStyle } from './mobile-avatar.js';
import { mobileCameraEnabled } from '../../services/mobile-camera.js';
import { notifyStateChanged } from '../../core/actions.js';

export async function openMobileCameraOptions(event) {
  if (!mobileCameraEnabled()) return switchCamera(event);
  setSettingsOpen(true);
  await updateSwitchCameraButton();
  document.getElementById('mobileCameraField')?.scrollIntoView({ block: 'nearest' });
}

export function setMobileCameraMode(open) {
  const next = !!open && isMobileLayout();
  S.mobileCameraMode = next;
  D.cameraPanel.classList.toggle('visible', next);
  document.body.classList.toggle('mobile-camera-mode', next);
  document.querySelector('.main-panel')?.classList.remove('cam-visible');
  D.btnMobileCamera?.setAttribute('aria-pressed', String(next));
  const label = D.btnMobileCamera?.querySelector('span:last-child');
  if (label) label.textContent = next ? '退出画面' : '画面';
  if (next) {
    requestAnimationFrame(applyMobileAvatarPosition);
    setTimeout(() => S.mobileCameraMode && applyMobileAvatarPosition(), 440);
  } else {
    clearMobileAvatarPositionStyle();
  }
  notifyStateChanged('mobile-camera-mode', ['session']);
}

export function initMobileCameraStage({ ensureSession }) {
  D.btnMobileCamera?.addEventListener('click', async () => {
    if (S.mobileSessionBusy) return;
    unlockPlayback();
    if (!S.mobileCameraMode && !S.capturing) {
      await ensureSession();
      if (!S.capturing) return;
    }
    setSettingsOpen(false);
    setMobileCameraMode(!S.mobileCameraMode);
  });
  D.btnMobileSwitchCamera?.addEventListener('click', openMobileCameraOptions);
  D.btnMobileSettings?.addEventListener('click', updateSwitchCameraButton);
  document.getElementById('mobileCameraSelect')?.addEventListener('change', switchCamera);
  document.getElementById('mobileResolutionSelect')?.addEventListener('change', switchCamera);
  navigator.mediaDevices?.addEventListener?.('devicechange', updateSwitchCameraButton);
  window.addEventListener('resize', () => {
    if (S.mobileCameraMode) requestAnimationFrame(applyMobileAvatarPosition);
  });
}
