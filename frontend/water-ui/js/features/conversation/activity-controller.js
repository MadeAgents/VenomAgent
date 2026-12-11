/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { showAgentReply, showSilent } from '../../ui/shared/dialogue-view.js';
import { showReasoning } from '../../ui/shared/thinking-view.js';

function rememberActivity(activityId) {
  if (!activityId) return true;
  if (S.seenActivityIds.has(activityId)) return false;
  S.seenActivityIds.add(activityId);
  if (S.seenActivityIds.size > 200) {
    const oldest = S.seenActivityIds.values().next().value;
    S.seenActivityIds.delete(oldest);
  }
  return true;
}

export function handleAgentActivity(activity) {
  if (!rememberActivity(activity.activity_id || '')) return;
  const text = String(activity.text || '').trim();
  if (activity.kind === 'thinking') {
    if (text) showReasoning(text);
  } else if (activity.kind === 'speak') {
    if (text) showAgentReply(text);
  } else if (activity.kind === 'silent') {
    showSilent(activity);
  }
}
