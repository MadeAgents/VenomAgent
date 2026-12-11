/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { flushInteractionsImmediately, pushInteraction } from './interaction-outbox.js';

export const POKE_AGGREGATE_IDLE_MS = 300;

let pendingPoke = null;
let pendingPokeTimer = null;

function flushPendingPoke() {
  const poke = pendingPoke;
  pendingPoke = null;
  pendingPokeTimer = null;
  if (!poke || poke.count <= 0) return;
  const repeated = poke.count > 1;
  pushInteraction(
    repeated ? 'doubleClick' : 'click',
    poke.x,
    poke.y,
    poke.count >= 4 ? 'high' : 'gentle',
    repeated ? `连续戳了${poke.count}次` : null,
  );
  flushInteractionsImmediately();
}

export function queuePokeInteraction(x, y) {
  if (pendingPoke === null) pendingPoke = { count: 0, x, y };
  pendingPoke.count += 1;
  pendingPoke.x = x;
  pendingPoke.y = y;
  if (pendingPokeTimer !== null) clearTimeout(pendingPokeTimer);
  pendingPokeTimer = setTimeout(flushPendingPoke, POKE_AGGREGATE_IDLE_MS);
}
