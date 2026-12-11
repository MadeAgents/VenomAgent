/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { D } from '../../ui/dom-registry.js';
import { triggerBurst } from './avatar-physics.js';
import {
  getReplyForState,
  hideAvatarDialogue,
  showAvatarDialogue,
} from '../../ui/shared/avatar-dialogue-view.js';

export const AvatarState = {
  current: 'IDLE',
  timer: 0,
  thinkingDuration: 0.1,
  respondDuration: 0.6,
  lastInteraction: 0,

  setState(nextState) {
    if (this.current === nextState) return;
    this.current = nextState;
    this.timer = 0;
    this.lastInteraction = performance.now() / 1000;
    if (nextState === 'THINKING') hideAvatarDialogue();
    else if (nextState === 'RESPONDING') showAvatarDialogue(getReplyForState('respond'));
    else if (nextState === 'BURSTING') {
      hideAvatarDialogue();
      triggerBurst();
    } else if (nextState === 'IDLE') {
      hideAvatarDialogue();
      if (D.hintText) D.hintText.style.opacity = '1';
    } else if (nextState === 'TOUCHED' || nextState === 'PRESSED') {
      if (D.hintText) D.hintText.style.opacity = '0.4';
    }
  },

  update(dt) {
    this.timer += dt;
    if (this.current === 'THINKING' && this.timer >= this.thinkingDuration) {
      this.setState('RESPONDING');
    } else if (this.current === 'RESPONDING' && this.timer >= this.respondDuration) {
      this.setState('IDLE');
    } else if (this.current === 'BURSTING'
      && !S.isBursting && S.burstParticles.length === 0
      && S.burstTimer > S.BURST_REARM_MS) {
      this.setState('THINKING');
    }
  },
};
