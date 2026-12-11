/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

export function readPreference(key, fallback = null) {
  try {
    const value = localStorage.getItem(key);
    return value === null ? fallback : value;
  } catch (_) {
    return fallback;
  }
}

export function readJsonPreference(key, fallback = null) {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch (_) {
    return fallback;
  }
}

export function writePreference(key, value) {
  try {
    localStorage.setItem(key, String(value));
  } catch (_) {}
}

export function writeJsonPreference(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (_) {}
}
