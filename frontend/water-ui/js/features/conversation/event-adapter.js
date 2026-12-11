/*
 * Copyright 2026 OPPO
 * Licensed under the Apache License, Version 2.0.
 */

import { S } from '../../core/store.js';
import { showAgentReply, showSilent } from '../../ui/shared/dialogue-view.js';
import { showReasoning } from '../../ui/shared/thinking-view.js';
import { showAsrCaption } from '../../ui/shared/asr-caption.js';
import { applyMissionState } from '../mission/mission-controller.js';
import { handleAgentActivity } from './activity-controller.js';
import {
  handleAsrStarted,
  handleAsrStopped,
  handleRealtimeAsr,
  hasRecentFinalAsr,
  isCurrentAsrEvent,
} from './asr-controller.js';
import { observePrioritySpeechAsr } from './priority-speech-controller.js';

function handleReply(msg, { playReplyAudio } = {}) {
  if (msg.preview) {
    if (msg.silent) showSilent(msg);
    else if (msg.text) showAgentReply(msg.text);
    return;
  }
  if (msg.silent) showSilent(msg);
  else if (msg.text) showAgentReply(msg.text);
  if (msg.audio_base64 && !S.streamingAudioActive) {
    playReplyAudio?.(msg.audio_base64, msg.text || '');
  }
}

function handlePerception(msg) {
  if (['realtime_speech_stopped', 'realtime_asr_result'].includes(msg.event_type)
      && !isCurrentAsrEvent(msg.payload || {})) return;
  if (msg.event_type === 'user_event') {
    const transcript = msg.payload?.transcript || '';
    console.log('[asr]', transcript);
    if (!hasRecentFinalAsr(transcript)) {
      handleRealtimeAsr({ ...msg.payload, transcript, is_final: true, phase: 'final' });
    }
  } else if (msg.event_type === 'realtime_speech_started') {
    observePrioritySpeechAsr(msg.payload || {});
    handleAsrStarted(msg.payload || {});
  } else if (msg.event_type === 'realtime_speech_stopped') {
    observePrioritySpeechAsr(msg.payload || {});
    handleAsrStopped(msg.payload || {});
  } else if (msg.event_type === 'realtime_asr_result') {
    observePrioritySpeechAsr(msg.payload || {});
    handleRealtimeAsr(msg.payload || {});
  }
}

function handleBrainStatus(msg) {
  console.log('[brain]', msg.event_type, msg.payload || {});
  if (msg.event_type === 'asr_notice') {
    if (!['listening', 'partial', 'processing'].includes(S.activeAsr.phase)) {
      showAsrCaption('notice', msg.payload?.message || '语音识别正在重试中');
    }
  } else if (msg.event_type === 'brain_silent') {
    showSilent(msg.payload || {});
  } else if (msg.event_type === 'agent_tool_call') {
    const toolName = msg.payload?.tool || 'unknown';
    const args = msg.payload?.args || {};
    if (toolName === 'reasoning' && args.thought) showReasoning(args.thought);
  } else if (msg.event_type === 'episode_completed') {
    const payload = msg.payload || {};
    if (payload.trigger === 'speech_final' && payload.transcript
        && !hasRecentFinalAsr(payload.transcript)) {
      handleRealtimeAsr({
        utterance_id: payload.trigger_id || payload.interaction_id || '',
        transcript: payload.transcript,
        is_final: true,
        phase: 'final',
      });
    }
  }
}

export function applyPresentationStatus(status) {
  if (status.mission_state) applyMissionState(status.mission_state);
}

export function handlePresentationEvent(msg, actions = {}) {
  if (msg.type === 'agent_activity') {
    handleAgentActivity(msg);
  } else if (msg.type === 'mission_state') {
    applyMissionState(msg);
  } else if (msg.type === 'reply') {
    handleReply(msg, actions);
  } else if (msg.type === 'perception') {
    handlePerception(msg);
  } else if (msg.type === 'brain_status') {
    handleBrainStatus(msg);
  } else if (msg.type === 'error') {
    console.warn('[server]', msg.message);
  } else {
    return false;
  }
  return true;
}
