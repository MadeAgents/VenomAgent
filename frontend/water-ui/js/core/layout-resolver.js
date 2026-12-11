/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

const MOBILE_LAYOUT_QUERY =
  '(max-width: 767px), (orientation: landscape) and (max-height: 600px) and (max-width: 1024px)';

export function isMobileLayout() {
  const override = new URLSearchParams(location.search).get('layout');
  if (override === 'mobile') return true;
  if (override === 'desktop') return false;
  return window.matchMedia(MOBILE_LAYOUT_QUERY).matches;
}

export function resolveLayoutMode() {
  return isMobileLayout() ? 'mobile' : 'desktop';
}

export function applyLayoutClass() {
  const mode = resolveLayoutMode();
  document.body.classList.toggle('layout-mobile', mode === 'mobile');
  document.body.classList.toggle('layout-desktop', mode === 'desktop');
  document.body.dataset.layout = mode;
  return mode;
}

export { MOBILE_LAYOUT_QUERY };
