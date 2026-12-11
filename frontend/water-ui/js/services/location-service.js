/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

export function readCurrentLocation() {
  if (!navigator.geolocation) return Promise.resolve(null);
  return new Promise(resolve => {
    navigator.geolocation.getCurrentPosition(
      position => resolve({
        lat: +position.coords.latitude.toFixed(6),
        lng: +position.coords.longitude.toFixed(6),
        accuracy: +position.coords.accuracy.toFixed(1),
        ts: position.timestamp,
      }),
      () => resolve(null),
      { enableHighAccuracy: false, timeout: 8000, maximumAge: 30000 },
    );
  });
}
