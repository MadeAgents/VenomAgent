/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { readCurrentLocation } from '../../services/location-service.js';

export async function requestLocation() {
  const location = await readCurrentLocation();
  if (location) S.lastLocation = location;
  return location;
}
