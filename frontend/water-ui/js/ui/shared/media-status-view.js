/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { D } from '../dom-registry.js';

export function renderCameraReady(ready) {
  if (D.camDot) D.camDot.className = ready ? 'dot on' : 'dot off';
  D.camVideo?.classList.toggle('active', ready);
  if (D.camPlaceholder) D.camPlaceholder.style.display = ready ? 'none' : '';
}

export function renderCameraSwitching() {
  if (D.camDot) D.camDot.className = 'dot warn';
}

export function renderMicrophoneReady(ready) {
  if (D.micDot) D.micDot.className = ready ? 'dot on' : 'dot off';
  if (D.dspDot) D.dspDot.className = ready ? 'dot on' : 'dot off';
}

export function renderCaptureState() {
  if (D.btnCapture) {
    D.btnCapture.textContent = S.capturing ? '停止采集' : '开始采集';
    D.btnCapture.className = S.capturing ? 'btn on' : 'btn off';
  }
  if (D.btnMicOnly) {
    D.btnMicOnly.style.display = S.capturing ? 'inline-block' : 'none';
    D.btnMicOnly.textContent = '静音';
    D.btnMicOnly.className = S.micOnlyActive ? 'btn muted' : 'btn off';
  }
}

export function renderMicrophoneSensitivity(gain) {
  if (D.micSensitivity) D.micSensitivity.value = String(gain);
  if (D.micSensitivityVal) D.micSensitivityVal.textContent = `${gain.toFixed(2)}x`;
}
