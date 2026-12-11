/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { renderMissionView } from '../../ui/shared/mission-view.js';

export function applyMissionState(missionState) {
  S.missionState = {
    schema_version: Number(missionState?.schema_version || 5),
    missions: Array.isArray(missionState?.missions) ? missionState.missions : [],
  };
  renderMissionView(S.missionState);
}
