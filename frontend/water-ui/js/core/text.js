/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

export function safeText(value) {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch (_) {
    return String(value);
  }
}
