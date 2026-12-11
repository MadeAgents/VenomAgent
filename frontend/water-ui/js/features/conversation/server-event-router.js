/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

import { S } from '../../core/store.js';
import { endAudioStream, enqueueAudioChunk, playAudioBase64, stopAllPlayback } from '../../services/audio-playback.js';
import { handlePresentationEvent } from './event-adapter.js';
import { applyAgentStatus } from '../session/agent-status-controller.js';
import { handleVideoProbeAck } from '../media/media-uplink.js';

export function routeServerEvent(message) {
  if (handlePresentationEvent(message, {
    playReplyAudio: (audioBase64, text) => {
      if (S.browserPlaybackEnabled === false) return;
      playAudioBase64(audioBase64, true, null, text);
    },
  })) return;

  switch (message.type) {
    case 'clock_probe_ack':
    case 'latency_probe_ack':
      handleVideoProbeAck(message);
      break;
    case 'status':
      applyAgentStatus(message);
      break;
    case 'audio_chunk':
      if (S.browserPlaybackEnabled === false) break;
      enqueueAudioChunk(message.audio_base64, message.text || '', message.task_id || '', Boolean(message.streaming));
      break;
    case 'audio_end':
      endAudioStream(message.task_id || '');
      break;
    case 'stop_audio':
      if (Number.isFinite(Number(message.payload?.delay_ms))) {
        S.audioInterruptDelayMs = Math.max(0, Number(message.payload.delay_ms));
      }
      stopAllPlayback();
      break;
    case 'face_overlay':
      S.faceOverlayMessageTs = performance.now();
      if (Array.isArray(message.image_size) && message.image_size.length >= 2) {
        S.faceOverlayImageSize = message.image_size;
      }
      if (Array.isArray(message.faces)) {
        S.faceOverlayFaces = message.faces;
        S.faceOverlayTs = S.faceOverlayMessageTs;
      }
      break;
    case 'vl_overlay':
      S.vlOverlay = message;
      S.vlOverlayTs = performance.now();
      break;
    default:
      break;
  }
}

export function reportServerEventError(error) {
  console.warn('[ws] 无法解析服务端消息:', error);
}
