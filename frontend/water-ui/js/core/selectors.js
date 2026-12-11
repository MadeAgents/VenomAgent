/* Copyright 2026 OPPO — Licensed under the Apache License, Version 2.0. */

export const isSessionActive = state => !!(state.agentRunning || state.capturing);
export const isAsrActive = state => (
  state.activeAsr?.phase === 'listening' || state.activeAsr?.phase === 'partial'
);
export const isListening = state => !!(
  state.prioritySpeechActive || state.prioritySpeechDraining || isAsrActive(state)
);
export const isSpeaking = state => !!state.agentAudioPlaying;
