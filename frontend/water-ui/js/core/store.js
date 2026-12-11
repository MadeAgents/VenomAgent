/*
 * Copyright 2026 OPPO
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */

// 所有共享状态统一放在这个可变对象里。ES module 的 `import * as ns` 命名空间是只读的，
// 所以这里导出一个普通 JS 对象，其他模块通过 `import { S }` 后直接修改 S 的属性。

export const S = {
  fluidAnimEnabled: true,
  reasoningTimer: null,
  asrHideTimer: null,

  // ── 画布常量 ──
  SIZE: 340,
  dpr: 1,
  CX: 170,
  CY: 170,

  // ── 会话 ──
  SESSION_ID: '',
  // Keep local wake/silence detection within the ASR endpointing window.
  // Audio capture timestamps are independent of this upload cadence.
  TICK_MS: 40,
  AUDIO_TICK_MS: 80,
  audioCaptureEndTs: 0,
  audioCaptureEndMonotonicMs: 0,
  audioCaptureEpoch: 0,
  audioCaptureSequence: 0,
  drainedAudioCaptureAgeMs: 0,
  capturePcm: null,
  drainedAudioEndTs: 0,
  lastAudioSendAt: 0,
  cameraFps: 25,
  videoSource: 'browser',
  audioSource: 'browser',
  browserPlaybackEnabled: false,
  embodimentIdentity: '',
  uploadFps: 25,
  isMobile: false,
  hasTouch: false,
  avatarVariant: 'classic',
  avatarVoiceDefaultActive: true,
  modelTypeValue: 'vl',

  // ── 陀螺仪 ──
  gyroEnabled: false,
  gyroBeta: 0,
  gyroGamma: 0,
  gyroAlpha: 0,
  gyroPermission: 'unknown',
  lastShakeTime: 0,
  // 加速度计低通滤波（分离重力分量）
  gravityX: 0,
  gravityY: 0,
  gravityZ: 0,

  // ── 音频 ──
  mediaStream: null,
  audioCtx: null,
  playbackCtx: null,
  captureAudioNodes: null,
  audioChunks: [],
  lastAudioLevel: 0,
  audioPlaybackToken: 0,
  audioPlaybackQueue: [],
  activeAudioSources: [],
  audioPlaying: false,
  streamingAudioActive: false,
  agentAudioPlaying: false,
  currentAgentAudioPlaybackId: '',
  audioResumeNotBefore: 0,
  audioStartDelayTimer: null,
  audioInterruptDelayMs: 250,
  cameraReady: false,
  micReady: false,
  capturing: false,
  videoUsesWebCodecs: false,
  micOnlyActive: false,
  prioritySpeechActive: false,
  prioritySpeechDraining: false,
  prioritySpeechCaptureId: '',
  prioritySpeechHasFinal: false,
  prioritySpeechOpenUtterance: false,
  prioritySpeechFirstAudioPending: false,
  prioritySpeechLastVoiceAt: 0,
  prioritySpeechLastFinalAt: 0,
  prioritySpeechAccumulatedText: '',
  prioritySpeechEndTimer: null,
  cameraFacingMode: 'user',
  cameraDeviceIds: { user: '', environment: '' },
  cameraSwitching: false,
  micSensitivityValue: 1.0,
  useTts: true,
  panelResizing: false,
  panelWidth: 320,
  mobileSessionBusy: false,
  mobileCameraMode: false,
  mobileAvatarPosition: { side: 'right', y: 0.12 },
  silenceDetectionEnabled: false,
  silenceRmsThresholdValue: 0.001,
  faceOverlayFaces: [],
  faceOverlayImageSize: [],
  faceOverlayTs: 0,
  faceOverlayMessageTs: 0,
  vlOverlay: null,
  vlOverlayTs: 0,

  // ── 交互 ──
  interactionQueue: [],
  activeAsr: {
    utteranceId: '', text: '', phase: 'idle', isFinal: true, startedAt: 0, startTs: 0,
  },
  asrListeningTimer: null,
  asrFinalizeTimer: null,
  recentFinalAsr: [],
  missionState: { schema_version: 5, missions: [] },
  seenActivityIds: new Set(),
  mouse: {
    x: -1000, y: -1000, prevX: -1000, prevY: -1000,
    isOverCanvas: false, isOverDrop: false, isPressed: false,
    swipeSpeed: 0, distanceToDrop: 9999,
    lastClickTime: 0, clickCount: 0, hoverDuration: 0, pressDuration: 0,
    lastSwipeTime: 0, hasDragged: false, highDragSent: false,
    maxDragForce: 0, maxDragX: 0, maxDragY: 0,
  },

  // ── 物理 ──
  physics: {
    scaleX: 1.0, scaleY: 1.0, targetScaleX: 1.0, targetScaleY: 1.0,
    velScaleX: 0, velScaleY: 0,
    offsetX: 0, offsetY: 0, targetOffsetX: 0, targetOffsetY: 0,
    velOffsetX: 0, velOffsetY: 0,
    shearX: 0, targetShearX: 0, velShearX: 0,
    pushX: 0, pushY: 0, targetPushX: 0, targetPushY: 0, velPushX: 0, velPushY: 0,
    mouseAngle: 0, mouseDist: 0,
    breathePhase: Math.random() * Math.PI * 2,
    pushSource: 'idle',  // 'drag' | 'gyro' | 'idle' — 驱动弹簧硬度
  },
  PUSH_LIMIT: 50,
  burstParticles: [],
  isBursting: false,
  burstTimer: 0,
  BURST_ATTRACT: 2.8,
  BURST_DAMPING: 0.82,
  BURST_REARM_MS: 0.15,
  BURST_MIN_DURATION: 1.5,   // 强制漫游时间（秒），期间粒子游走、屏蔽交互

  // ── 径向轮廓变形 ──
  RADIAL_N: 120,
  RADIAL_BASE_R: 90,
  radialPoints: [],

  // ── 眼睛动画 ──
  eye: {
    blinkTimer: 3.0,
    blinkCooldown: 0,
    blinkPhase: 'open',    // 'open' | 'closing' | 'closed' | 'opening'
    squint: 0,             // 0=正常 1=完全眯眼
    surprise: 0,           // 0=正常 1=惊讶瞪眼
    lookX: 0,
    lookY: 0,
    targetLookX: 0,
    targetLookY: 0,
    wanderTimer: 1.2,
  },

  // ── 网络 ──
  ws: null,
  wsReady: false,
  // Image encoding is deliberately independent from priority audio/control
  // delivery. At most two frames are encoded concurrently, and only the newest
  // completed frame is retained for the next media tick.
  mediaSendInFlight: false,
  mediaCaptureInFlight: 0,
  mediaCaptureToken: 0,
  mediaCaptureStartedAt: 0,
  mediaCaptureRetryNotBefore: 0,
  mediaPendingFrame: null,
  mediaPendingFrameSourceTs: 0,
  mediaLastAcceptedFrameSourceTs: 0,
  wsCongestedSince: 0,
  mediaBackpressurePaused: false,
  agentRunning: false,
  agentCommandPending: false,
  proactiveEnabledValue: false,
  outputVoiceValue: 'Ethan',
  vadThresholdValue: 0.6,
  thinkingEnabledValue: false,
  thinkingProactiveEnabledValue: false,
  thinkingEffortValue: '',
  sendCount: 0,
  lastLocation: null,
  locTimer: 0,

  // ── 主循环 ──
  lastTime: 0,
  tickAccum: 0,

  // ── 对话框 ──
  dialogueTimer: null,

  // ── 响应文案 ──
  replies: {
    click: ['呀！别戳我！', '轻一点嘛…', '噗！'],
    doubleClick: ['啊啊！两连击！', '停停停！'],
    swipe: ['咻——！碎了！', '哇！好快！'],
    burst: ['哎呀！破掉了…', '糟糕…'],
    respond: ['呼…恢复了。', '又完整了~', '聚合完成！'],
    hover: ['嗯…有东西靠近…', '谁？'],
    drag: ['诶诶诶！别拉我！', '要被拽走了…'],
    release: ['嗖——弹回来了！', '呼…回来了。', '弹性十足！'],
  },
};

function bridgeSlice(keys) {
  const slice = {};
  for (const key of keys) {
    Object.defineProperty(slice, key, {
      enumerable: true,
      get: () => S[key],
      set: value => { S[key] = value; },
    });
  }
  return slice;
}

// Domain-oriented state view for new modules. The flat S object remains as a
// temporary compatibility facade while legacy animation modules are migrated.
export const store = Object.freeze({
  session: bridgeSlice([
    'SESSION_ID', 'agentRunning', 'agentCommandPending', 'mobileSessionBusy',
  ]),
  connection: bridgeSlice([
    'ws', 'wsReady', 'sendCount', 'wsCongestedSince', 'mediaBackpressurePaused',
    'mediaSendInFlight', 'mediaCaptureInFlight', 'mediaCaptureToken',
    'mediaCaptureStartedAt',
    'mediaCaptureRetryNotBefore', 'mediaPendingFrame',
    'mediaPendingFrameSourceTs', 'mediaLastAcceptedFrameSourceTs',
  ]),
  media: bridgeSlice([
    'mediaStream', 'audioCtx', 'playbackCtx', 'captureAudioNodes', 'audioChunks',
    'cameraReady', 'micReady', 'capturing', 'micOnlyActive',
    'prioritySpeechActive', 'prioritySpeechDraining', 'prioritySpeechCaptureId',
    'prioritySpeechHasFinal', 'prioritySpeechOpenUtterance',
    'prioritySpeechFirstAudioPending',
    'prioritySpeechLastVoiceAt', 'prioritySpeechLastFinalAt',
    'prioritySpeechAccumulatedText', 'prioritySpeechEndTimer', 'cameraFacingMode',
    'cameraDeviceIds', 'cameraSwitching',
    'micSensitivityValue', 'lastAudioLevel', 'cameraFps', 'uploadFps',
    'videoSource', 'audioSource', 'browserPlaybackEnabled', 'embodimentIdentity',
    'silenceDetectionEnabled',
    'silenceRmsThresholdValue', 'videoUsesWebCodecs',
  ]),
  conversation: bridgeSlice([
    'activeAsr', 'asrListeningTimer', 'asrFinalizeTimer', 'recentFinalAsr',
    'reasoningTimer', 'dialogueTimer',
    'audioPlaying', 'streamingAudioActive', 'agentAudioPlaying',
    'currentAgentAudioPlaybackId',
  ]),
  mission: bridgeSlice(['missionState']),
  avatar: bridgeSlice([
    'avatarVariant', 'avatarVoiceDefaultActive', 'physics', 'eye',
    'burstParticles', 'isBursting', 'burstTimer', 'radialPoints',
  ]),
  preferences: bridgeSlice([
    'proactiveEnabledValue', 'outputVoiceValue', 'vadThresholdValue',
    'thinkingEnabledValue', 'thinkingProactiveEnabledValue',
    'thinkingEffortValue', 'modelTypeValue', 'useTts',
  ]),
  ui: bridgeSlice([
    'isMobile', 'hasTouch', 'mobileCameraMode', 'mobileAvatarPosition',
    'panelResizing', 'panelWidth',
  ]),
});

// 初始化纯共享运行状态；DOM 和画布初始化由 UI/Avatar 模块负责。
export function initState() {
  S.SESSION_ID = 'water-' + Date.now().toString(36);
  S.isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
  S.hasTouch = 'ontouchstart' in window || navigator.maxTouchPoints > 0;
  S.dpr = Math.min(window.devicePixelRatio || 1, 2);
  document.body.classList.toggle('is-mobile', S.isMobile);

  S.lastTime = performance.now();
}
