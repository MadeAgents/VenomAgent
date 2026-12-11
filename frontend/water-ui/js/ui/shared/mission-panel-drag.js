/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

const POSITION_KEY = 'water-ui.mission-panel-position.v1';
const VIEWPORT_MARGIN = 12;
const DRAG_THRESHOLD = 4;

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), Math.max(min, max));
}

function readSavedPosition() {
  try {
    const value = JSON.parse(localStorage.getItem(POSITION_KEY) || 'null');
    if (Number.isFinite(value?.left) && Number.isFinite(value?.top)) return value;
  } catch (error) {
    console.warn('[mission] 无法读取卡片位置:', error);
  }
  return null;
}

function savePosition(left, top) {
  try {
    localStorage.setItem(POSITION_KEY, JSON.stringify({ left, top }));
  } catch (error) {
    console.warn('[mission] 无法保存卡片位置:', error);
  }
}

export function initMissionPanelDrag(panel) {
  const handle = panel?.querySelector('.mission-summary');
  if (!panel || !handle) return;

  let drag = null;
  let suppressNextClick = false;
  let resizeFrame = 0;

  function applyPosition(left, top) {
    const maxLeft = window.innerWidth - panel.offsetWidth - VIEWPORT_MARGIN;
    const maxTop = window.innerHeight - panel.offsetHeight - VIEWPORT_MARGIN;
    const nextLeft = clamp(left, VIEWPORT_MARGIN, maxLeft);
    const nextTop = clamp(top, VIEWPORT_MARGIN, maxTop);

    panel.classList.add('mission-panel--positioned');
    panel.style.left = `${Math.round(nextLeft)}px`;
    panel.style.top = `${Math.round(nextTop)}px`;
    panel.style.right = 'auto';
    panel.style.bottom = 'auto';
    panel.style.transform = 'none';
    return { left: nextLeft, top: nextTop };
  }

  function clampToViewport() {
    if (!panel.classList.contains('mission-panel--positioned') || panel.hidden) return;
    const rect = panel.getBoundingClientRect();
    applyPosition(rect.left, rect.top);
  }

  const savedPosition = readSavedPosition();
  if (savedPosition) applyPosition(savedPosition.left, savedPosition.top);

  handle.addEventListener('pointerdown', event => {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    const rect = panel.getBoundingClientRect();
    drag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      startLeft: rect.left,
      startTop: rect.top,
      moved: false,
    };
    handle.setPointerCapture?.(event.pointerId);
  });

  handle.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.pointerId) return;
    const deltaX = event.clientX - drag.startX;
    const deltaY = event.clientY - drag.startY;
    if (!drag.moved && Math.hypot(deltaX, deltaY) < DRAG_THRESHOLD) return;

    if (!drag.moved) {
      drag.moved = true;
      panel.classList.add('dragging');
    }
    event.preventDefault();
    applyPosition(drag.startLeft + deltaX, drag.startTop + deltaY);
  });

  function finishDrag(event, allowClickSuppression) {
    if (!drag || event.pointerId !== drag.pointerId) return;
    const moved = drag.moved;
    drag = null;
    panel.classList.remove('dragging');
    handle.releasePointerCapture?.(event.pointerId);

    if (moved) {
      const rect = panel.getBoundingClientRect();
      savePosition(rect.left, rect.top);
      suppressNextClick = allowClickSuppression;
      setTimeout(() => { suppressNextClick = false; }, 0);
    }
  }

  handle.addEventListener('pointerup', event => finishDrag(event, true));
  handle.addEventListener('pointercancel', event => finishDrag(event, false));
  handle.addEventListener('click', event => {
    if (!suppressNextClick) return;
    event.preventDefault();
    event.stopPropagation();
    suppressNextClick = false;
  }, true);

  panel.addEventListener('toggle', () => requestAnimationFrame(clampToViewport));
  new MutationObserver(() => requestAnimationFrame(clampToViewport)).observe(panel, {
    attributes: true,
    attributeFilter: ['hidden'],
  });
  window.addEventListener('resize', () => {
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(clampToViewport);
  });
}
