/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */
import { S } from '../../core/store.js';
import { APP_EVENT, onAppEvent } from '../../core/app-events.js';
import { isMobileLayout } from '../../core/layout-resolver.js';

export function initMobilePreviewLock() {
  const button = document.getElementById('btnMobilePreviewLock');
  const shield = document.getElementById('mobilePreviewLockShield');
  const unlock = document.getElementById('btnMobilePreviewUnlock');
  const hint = document.getElementById('mobilePreviewUnlockHint');
  const panel = document.querySelector('.main-panel');
  if (!button || !shield || !unlock || !hint || !panel) return;
  let locked = false;
  let timer = null;
  let ready = false;
  let pointerId = null;
  let key = null;
  let previousInert = false;
  let pendingFullscreen = false;
  let fullscreenCancelled = false;
  const eligible = () => isMobileLayout() && S.videoSource === 'browser' && S.mobileCameraMode && S.capturing;
  function cancelHold() {
    clearTimeout(timer);
    timer = null;
    ready = false;
    pointerId = key = null;
    unlock.classList.remove('holding');
    hint.textContent = '长按 1 秒后松开解锁';
  }
  function setLocked(value) {
    if (locked === value) return;
    cancelHold();
    locked = value;
    if (locked) { previousInert = panel.inert; panel.inert = true; }
    else panel.inert = previousInert;
    shield.hidden = !locked;
    document.body.classList.toggle('mobile-preview-locked', locked);
    button.setAttribute('aria-pressed', String(locked));
    if (locked) unlock.focus({ preventScroll: true });
    else if (eligible()) button.focus({ preventScroll: true });
    if (!locked) {
      fullscreenCancelled = true;
      exitPreviewFullscreen();
    }
  }
  function exitPreviewFullscreen() {
    if (document.fullscreenElement !== document.documentElement) return;
    try { Promise.resolve(document.exitFullscreen()).catch(() => {}); } catch (_) {}
  }
  function requestLock() {
    if (!eligible() || locked || pendingFullscreen) return;
    if (document.fullscreenElement === document.documentElement) { setLocked(true); return; }
    const root = document.documentElement;
    if (!root?.requestFullscreen) return;
    pendingFullscreen = true;
    fullscreenCancelled = false;
    let request;
    try { request = root.requestFullscreen({ navigationUI: 'hide' }); }
    catch (error) { request = Promise.reject(error); }
    Promise.resolve(request).then(() => {
      if (fullscreenCancelled || !eligible()) {
        if (!locked) exitPreviewFullscreen();
        return;
      }
      setLocked(document.fullscreenElement === root);
    }).catch(() => {
      // Keep controls usable when the browser rejects fullscreen.
      setLocked(false);
    }).finally(() => {
      pendingFullscreen = false;
    });
  }
  function sync() {
    const available = eligible();
    if (!available && pendingFullscreen) fullscreenCancelled = true;
    if (locked && !available) setLocked(false);
    button.hidden = !available;
  }
  function beginHold() {
    unlock.classList.add('holding');
    timer = setTimeout(() => { ready = true; hint.textContent = '松开解锁'; }, 1000);
  }
  button.addEventListener('click', requestLock);
  unlock.addEventListener('pointerdown', event => {
    event.preventDefault();
    if (!locked || event.button !== 0 || pointerId !== null || key !== null) return;
    pointerId = event.pointerId;
    try { unlock.setPointerCapture(event.pointerId); }
    catch (_) { cancelHold(); return; }
    beginHold();
  });
  unlock.addEventListener('pointermove', event => {
    if (event.pointerId !== pointerId) return;
    const rect = unlock.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) cancelHold();
  });
  unlock.addEventListener('pointerup', event => {
    event.preventDefault();
    if (event.pointerId !== pointerId) return;
    if (ready) setLocked(false);
    else cancelHold();
  });
  unlock.addEventListener('pointercancel', cancelHold);
  unlock.addEventListener('lostpointercapture', cancelHold);
  unlock.addEventListener('keydown', event => {
    if (![' ', 'Enter'].includes(event.key)) return;
    event.preventDefault();
    if (!locked || event.repeat || key !== null || pointerId !== null) return;
    key = event.key;
    beginHold();
  });
  unlock.addEventListener('keyup', event => {
    if (event.key !== key) return;
    event.preventDefault();
    if (ready) setLocked(false);
    else cancelHold();
  });
  unlock.addEventListener('blur', cancelHold);
  // Swallow gestures and synthetic clicks without changing capture or playback.
  for (const type of ['pointerdown', 'pointerup', 'mousedown', 'mouseup', 'click', 'dblclick', 'contextmenu', 'touchstart', 'touchmove', 'touchend', 'wheel', 'keydown', 'keyup']) {
    document.addEventListener(type, event => {
      if (!locked) return;
      if (unlock.contains(event.target) && ['pointerdown', 'pointerup', 'keydown', 'keyup'].includes(type)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
    }, { capture: true, passive: false });
  }
  document.addEventListener('visibilitychange', cancelHold);
  document.addEventListener('fullscreenchange', () => {
    if (document.fullscreenElement === document.documentElement) {
      // Only a request made by this control may activate the preview lock.
      if (pendingFullscreen && !fullscreenCancelled && eligible()) setLocked(true);
    } else {
      if (pendingFullscreen) fullscreenCancelled = true;
      setLocked(false);
    }
  });
  window.addEventListener('blur', cancelHold);
  window.addEventListener('resize', sync);
  onAppEvent(APP_EVENT.STATE_CHANGED, sync);
  sync();
}
