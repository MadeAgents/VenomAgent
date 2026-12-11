/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

export const DESKTOP_SHELL_TEMPLATE = `
<div class="app-layout desktop-shell-root" data-shell="desktop">
  <details class="mission-panel" id="missionPanel" open hidden>
    <summary class="mission-summary">
      <span class="mission-title">Mission</span>
      <span class="mission-count" id="missionCount">0 项</span>
    </summary>
    <div class="mission-list" id="missionList"></div>
  </details>

  <div class="main-panel">
    <div class="main-container">
      <div class="control-bar">
        <button class="btn off" id="btnAgent">启动 Agent</button>
        <button class="btn off" id="btnCapture">开始采集</button>
        <button class="btn off" id="btnMicOnly" style="display:none">静音</button>
        <button class="btn priority-speech-btn" id="btnPrioritySpeech" type="button">按住说话</button>
        <button class="btn on" id="fluidBtn" title="切换流体动效">流体动效</button>
        <button class="btn settings-toggle-btn" id="btnSettings" title="展开/收起设置">
          <span class="settings-toggle-icon">⚙</span>
        </button>
      </div>

      <div class="status-bar" id="statusBar">
        <span class="status-item"><span class="dot off" id="camDot"></span>画面</span>
        <span class="status-item"><span class="dot off" id="micDot"></span>声音</span>
        <span class="status-item"><span class="dot off" id="dspDot"></span>降噪</span>
        <span class="status-item"><span class="dot off" id="wsDot"></span>传输</span>
        <span class="status-item"><span class="dot off" id="agentDot"></span>Agent</span>
        <span class="status-item" id="pkgCount">0</span>
      </div>

      <div class="settings-panel" id="settingsPanel">
        <div class="settings-inner">
          <label class="avatar-picker" for="avatarVariant">
            <span>形象</span>
            <select id="avatarVariant" aria-label="选择水滴形象">
              <option value="classic" selected>毒液</option>
              <option value="sunny">太阳蛋</option>
              <option value="littleO">小O</option>
            </select>
          </label>
          <label class="avatar-picker" for="modelType">
            <span>模型</span>
            <select id="modelType" aria-label="选择模型类型">
              <option value="vl" selected>VL - deepseek-flash</option>
            </select>
          </label>
          <div class="mic-sensitivity-row">
            <label for="micSensitivity">麦克风灵敏度</label>
            <input type="range" id="micSensitivity" min="0.1" max="3.0" step="0.01" value="1.0">
            <span class="mic-sensitivity-val" id="micSensitivityVal">1.0x</span>
          </div>
          <div class="think-row">
            <label class="think-toggle" for="browserTtsEnabled">
              <input type="checkbox" id="browserTtsEnabled">
              <span>网页 TTS 播放</span>
            </label>
            <label class="think-toggle" for="thinkingEnabled">
              <input type="checkbox" id="thinkingEnabled">
              <span>思考模式</span>
            </label>
            <label class="think-toggle" for="thinkingProactiveEnabled">
              <input type="checkbox" id="thinkingProactiveEnabled">
              <span>主动思考</span>
            </label>
            <label class="think-picker" for="thinkingEffort">
              <span>强度</span>
              <select id="thinkingEffort" aria-label="思考强度">
                <option value="" selected>默认</option>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
              </select>
            </label>
          </div>
        </div>
      </div>

      <div class="reasoning-bubble" id="reasoningBubble" aria-live="polite">
        <span class="reasoning-kind">Thinking</span>
        <span class="reasoning-text" id="reasoningText"></span>
      </div>

      <div class="canvas-wrapper" id="canvasWrapper">
        <canvas id="waterCanvas" aria-label="黑色水珠角色"></canvas>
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

      <p class="hint-text" id="hintText">戳一戳 · 快速划过 · 水珠破碎与聚合</p>
    </div>
  </div>

  <div class="camera-panel" id="cameraPanel">
    <button class="toggle-cam-btn" id="toggleCamBtn" title="展开/收起摄像头与运行日志">
      <span class="toggle-icon">◀</span>
    </button>
    <div class="panel-resize-handle" id="panelResizeHandle" title="拖动调整宽度"></div>
    <div class="agent-config-panel">
      <label for="proactiveEnabled">主动开口</label>
      <input type="checkbox" id="proactiveEnabled" class="agent-config-toggle">
      <label for="vadThreshold">VAD 阈值</label>
      <select id="vadThreshold">
        <option value="0.4">0.4 敏感</option>
        <option value="0.5">0.5</option>
        <option value="0.6" selected>0.6 默认</option>
        <option value="0.7">0.7</option>
        <option value="0.8">0.8 迟钝</option>
      </select>
      <label for="silenceDetection">静音检测</label>
      <select id="silenceDetection">
        <option value="off" selected>关闭</option>
        <option value="on">开启</option>
      </select>
      <label for="silenceRmsThreshold">静音阈值</label>
      <select id="silenceRmsThreshold">
        <option value="0.0005">0.0005 敏感</option>
        <option value="0.001" selected>0.001 默认</option>
        <option value="0.002">0.002</option>
        <option value="0.005">0.005 迟钝</option>
      </select>
      <label for="audioMode">输出模式</label>
      <select id="audioMode">
        <option value="tts" selected>TTS 合成</option>
      </select>
      <label for="outputVoice">输出音色</label>
      <select id="outputVoice">
        <option value="Ethan" selected>Ethan</option>
        <option value="Maia">Maia</option>
        <option value="Dylan">Dylan（北京话）</option>
        <option value="Peter">Peter（天津话）</option>
        <option value="Kiki">Kiki（粤语）</option>
        <option value="Jada">Jada（上海话）</option>
        <option value="Nofish">Nofish</option>
      </select>
    </div>
    <div class="cam-preview-inner">
      <video id="camVideo" autoplay playsinline muted></video>
      <canvas id="faceOverlayCanvas" class="face-overlay-canvas"></canvas>
      <p class="cam-placeholder" id="camPlaceholder">摄像头预览</p>
    </div>
  </div>
</div>`;

export function mountDesktopTemplate(root) {
  root.innerHTML = DESKTOP_SHELL_TEMPLATE;
}
