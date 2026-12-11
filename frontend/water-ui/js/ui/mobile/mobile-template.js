/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

export const MOBILE_SHELL_TEMPLATE = `
<div class="app-layout mobile-shell-root" data-shell="mobile">
  <details class="mission-panel" id="missionPanel" hidden>
    <summary class="mission-summary">
      <span class="mission-title">跟踪事项</span>
      <span class="mission-count" id="missionCount">0 项</span>
    </summary>
    <div class="mission-list" id="missionList"></div>
  </details>

  <div class="main-panel">
    <div class="main-container">
      <div class="mobile-topbar" aria-live="polite">
        <span class="mobile-status-pill">
          <span class="mobile-status-dot" id="mobileStatusDot"></span>
          <span id="mobileStatusText">正在连接</span>
        </span>
        <button class="mobile-top-settings" id="btnMobileTopSettings" type="button" aria-label="设置" aria-expanded="false">⚙</button>
      </div>

      <div class="settings-panel" id="settingsPanel">
        <div class="mobile-settings-heading">
          <div>
            <strong>设置</strong>
            <span>保留常用的陪伴选项</span>
          </div>
          <button class="mobile-sheet-close" id="btnMobileSettingsClose" type="button" aria-label="关闭设置">×</button>
        </div>
        <div class="settings-inner">
          <label class="avatar-picker" for="avatarVariant">
            <span>形象</span>
            <select id="avatarVariant" aria-label="选择水滴形象">
              <option value="classic" selected>毒液</option>
              <option value="sunny">太阳蛋</option>
              <option value="littleO">小O</option>
            </select>
          </label>
          <div class="mic-sensitivity-row">
            <label for="micSensitivity">麦克风灵敏度</label>
            <input type="range" id="micSensitivity" min="0.1" max="3.0" step="0.01" value="1.0">
            <span class="mic-sensitivity-val" id="micSensitivityVal">1.0x</span>
          </div>
          <div class="mobile-settings-grid">
            <div id="mobileCameraField" hidden><label class="mobile-setting-field">
              <span>摄像头</span>
              <select id="mobileCameraSelect" aria-label="摄像头" disabled></select>
            </label></div>
            <div id="mobileResolutionField" hidden><label class="mobile-setting-field">
              <span>分辨率</span>
              <select id="mobileResolutionSelect" aria-label="分辨率" disabled>
                <option value="" disabled>设备默认</option>
                <option value="480">480P</option>
                <option value="720">720P</option>
                <option value="1080">1080P</option>
              </select>
            </label></div>
            <label class="mobile-setting-field" for="mobileOutputVoice">
              <span>音色</span>
              <select id="mobileOutputVoice">
                <option value="Ethan" selected>Ethan</option>
                <option value="Maia">Maia</option>
                <option value="Dylan">Dylan（北京话）</option>
                <option value="Peter">Peter（天津话）</option>
                <option value="Kiki">Kiki（粤语）</option>
                <option value="Jada">Jada（上海话）</option>
                <option value="Nofish">Nofish</option>
              </select>
            </label>
            <label class="mobile-setting-toggle" id="mobileMicrophoneField" for="mobileMicrophoneEnabled">
              <span>
                <strong>麦克风</strong>
                <small>用手机麦克风听你说话，关闭后不再上传声音</small>
              </span>
              <input type="checkbox" id="mobileMicrophoneEnabled" checked>
            </label>
            <label class="mobile-setting-toggle" for="browserTtsEnabled">
              <span><strong>网页 TTS 播放</strong><small>在本机播放语音回复</small></span>
              <input type="checkbox" id="browserTtsEnabled">
            </label>
            <label class="mobile-setting-toggle" for="mobileSubtitlesEnabled">
              <span>
                <strong>对话字幕</strong>
                <small>实时显示我说的话和角色回答</small>
              </span>
              <input type="checkbox" id="mobileSubtitlesEnabled" checked>
            </label>
          </div>
        </div>
      </div>
      <button class="mobile-sheet-backdrop" id="mobileSheetBackdrop" type="button" aria-label="关闭设置"></button>

      <div class="reasoning-bubble" id="reasoningBubble" role="button" tabindex="0" aria-expanded="false" title="点击展开或收起 Thinking">
        <span class="reasoning-kind">Thinking</span>
        <span class="reasoning-text" id="reasoningText"></span>
      </div>

      <div class="canvas-wrapper" id="canvasWrapper">
        <canvas id="waterCanvas" aria-label="黑色水珠角色"></canvas>
        <button class="mobile-avatar-drag-handle mobile-only" id="mobileAvatarDragHandle" type="button" aria-label="拖动角色位置">⠿</button>
      </div>

      <div class="conversation-stack">
        <div class="asr-bubble" id="asrBubble" role="status" aria-live="polite" aria-hidden="true">
          <span class="asr-kind" id="asrKind">Listening</span>
          <span class="asr-text" id="asrText">正在聆听…</span>
        </div>
        <div class="dialogue-bubble" id="dialogueBubble">
          <span class="dialogue-kind" id="dialogueKind"></span>
          <span class="reply-text" id="replyText"></span><span class="cursor-blink" id="cursorBlink"></span>
        </div>
      </div>

      <nav class="mobile-action-dock" aria-label="主要操作">
        <button class="mobile-dock-btn" id="btnMobileCamera" type="button" aria-pressed="false">
          <span class="mobile-dock-icon">▣</span><span>画面</span>
        </button>
        <button class="mobile-dock-btn mobile-start-btn" id="btnMobileStart" type="button">
          <span class="mobile-dock-icon">●</span><span id="mobileStartLabel">启动</span>
        </button>
        <button class="mobile-dock-btn mobile-talk-btn" id="btnMobilePrioritySpeech" type="button">
          <span class="mobile-dock-icon">◉</span><span>按住说话</span>
        </button>
        <button class="mobile-dock-btn" id="btnMobileSettings" type="button" aria-expanded="false">
          <span class="mobile-dock-icon">⚙</span><span>设置</span>
        </button>
      </nav>
      <button class="mobile-switch-camera" id="btnMobileSwitchCamera" type="button" hidden>切后摄</button>
      <button class="mobile-preview-lock-button" id="btnMobilePreviewLock" type="button" aria-label="锁定画面，防止误触" aria-pressed="false" hidden>锁定</button>
    </div>
  </div>

  <div class="camera-panel" id="cameraPanel">
    <div class="cam-preview-inner">
      <video id="camVideoBackdrop" class="camera-video-backdrop" autoplay playsinline muted aria-hidden="true"></video>
      <video id="camVideo" autoplay playsinline muted></video>
      <canvas id="faceOverlayCanvas" class="face-overlay-canvas"></canvas>
      <p class="cam-placeholder" id="camPlaceholder">摄像头预览</p>
    </div>
  </div>
  <div class="mobile-preview-lock-shield" id="mobilePreviewLockShield" hidden>
    <button class="mobile-preview-unlock-button" id="btnMobilePreviewUnlock" type="button" aria-label="长按一秒后松开，解锁画面">
      <span>画面已锁定</span>
      <small id="mobilePreviewUnlockHint" aria-live="polite">长按 1 秒后松开解锁</small>
    </button>
  </div>
</div>`;

export function mountMobileTemplate(root) {
  root.innerHTML = MOBILE_SHELL_TEMPLATE;
}
