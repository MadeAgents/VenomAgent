/* Copyright 2026 OPPO
 * SPDX-License-Identifier: Apache-2.0 */

const debugStartBtn = document.querySelector("#debugStartBtn");
const debugStopBtn = document.querySelector("#debugStopBtn");
const debugVideo = document.querySelector("#debugVideo");
const debugCanvas = document.querySelector("#debugCanvas");
const debugOverlayBoxes = document.querySelector("#debugOverlayBoxes");
const debugOverlayStatus = document.querySelector("#debugOverlayStatus");
const debugEmpty = document.querySelector("#debugEmpty");
const debugSessionId = document.querySelector("#debugSessionId");
const debugFps = document.querySelector("#debugFps");
const debugTimeoutSec = document.querySelector("#debugTimeoutSec");
const debugWidth = document.querySelector("#debugWidth");
const debugMaxFaces = document.querySelector("#debugMaxFaces");
const debugReturnFaceImage = document.querySelector("#debugReturnFaceImage");
const debugNotice = document.querySelector("#debugNotice");
const debugState = document.querySelector("#debugState");
const debugRequestCount = document.querySelector("#debugRequestCount");
const debugSkippedCount = document.querySelector("#debugSkippedCount");
const debugErrorCount = document.querySelector("#debugErrorCount");
const debugLatency = document.querySelector("#debugLatency");
const debugTimings = document.querySelector("#debugTimings");
const debugMatches = document.querySelector("#debugMatches");
const debugFaces = document.querySelector("#debugFaces");
const debugPersonsJson = document.querySelector("#debugPersonsJson");
const debugPayloadJson = document.querySelector("#debugPayloadJson");
const debugRawJson = document.querySelector("#debugRawJson");
const debugLog = document.querySelector("#debugLog");

let debugStream = null;
let debugTimer = null;
let debugInFlight = false;
let debugRequests = 0;
let debugSkipped = 0;
let debugErrors = 0;
let lastOverlayFaces = [];
let lastOverlayImageSize = null;

const MEMORY_BINDING_STATUSES = new Set(["confirmed", "known"]);

function proxyRelativeUrl(url) {
  return String(url || "").replace(/^\/+/, "");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function card(content) {
  const item = document.createElement("div");
  item.className = "card";
  item.innerHTML = content;
  return item;
}

function setDebugNotice(message = "", type = "") {
  debugNotice.textContent = message;
  debugNotice.className = type ? `notice ${type}` : "notice";
}

async function postJson(url, body = {}) {
  const config = currentDebugConfig();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), config.timeoutMs);
  try {
    const response = await fetch(proxyRelativeUrl(url), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "请求失败");
    }
    if (data && typeof data === "object") {
      const headerTimings = {
        monitor_body_read_ms: numberHeader(response, "X-Venom-Monitor-Body-Read-Ms"),
        monitor_upstream_ms: numberHeader(response, "X-Venom-Monitor-Upstream-Ms"),
        monitor_proxy_ms: numberHeader(response, "X-Venom-Monitor-Proxy-Ms"),
        monitor_request_bytes: numberHeader(response, "X-Venom-Monitor-Request-Bytes"),
        monitor_response_bytes: numberHeader(response, "X-Venom-Monitor-Response-Bytes"),
      };
      data.timings = data.timings && typeof data.timings === "object" ? data.timings : {};
      for (const [key, value] of Object.entries(headerTimings)) {
        if (value !== undefined) data.timings[key] = value;
      }
    }
    return data;
  } finally {
    clearTimeout(timeout);
  }
}

function numberHeader(response, name) {
  const raw = response.headers.get(name);
  if (raw === null || raw === "") return undefined;
  const value = Number(raw);
  return Number.isFinite(value) ? value : undefined;
}

function currentDebugConfig() {
  const fps = Math.max(0.2, Number(debugFps.value || 20));
  const timeoutSec = Math.max(0.5, Number(debugTimeoutSec.value || 2.5));
  return {
    sessionId: debugSessionId.value.trim() || "default",
    fps,
    intervalMs: Math.max(50, Math.round(1000 / fps)),
    timeoutSec,
    timeoutMs: Math.round(timeoutSec * 1000),
    width: Math.max(160, Number(debugWidth.value || 640)),
    maxFaces: Math.max(1, Number(debugMaxFaces.value || 5)),
    returnFaceImage: debugReturnFaceImage.checked,
  };
}

function updateDebugCounters(latency = "-") {
  debugRequestCount.textContent = String(debugRequests);
  debugSkippedCount.textContent = String(debugSkipped);
  debugErrorCount.textContent = String(debugErrors);
  debugLatency.textContent = String(latency);
}

function setRunningState(running) {
  debugState.textContent = running ? "RUNNING" : "STOPPED";
  debugState.classList.toggle("running", running);
  debugStartBtn.disabled = running;
  debugStopBtn.disabled = !running;
  debugVideo.style.display = running ? "block" : "none";
  debugEmpty.style.display = running ? "none" : "grid";
}

function explainCameraError(error) {
  if (!navigator.mediaDevices?.getUserMedia) {
    return "当前浏览器不支持摄像头 API。请使用 Chrome/Edge，并通过 http://127.0.0.1:9765 或 http://localhost:9765 打开页面。";
  }
  if (
    window.location.protocol !== "https:" &&
    !["localhost", "127.0.0.1"].includes(window.location.hostname)
  ) {
    return "浏览器摄像头只允许 HTTPS 或 localhost/127.0.0.1。请用 http://127.0.0.1:9765 打开。";
  }
  if (error?.name === "NotAllowedError") {
    return "浏览器拒绝了摄像头权限，请在地址栏权限设置里允许摄像头后重试。";
  }
  if (error?.name === "NotFoundError") {
    return "没有找到可用摄像头。";
  }
  if (error?.name === "AbortError") {
    return `请求超过 Venom 模拟超时 ${currentDebugConfig().timeoutSec}s，已中断。`;
  }
  return error?.message || "打开摄像头失败";
}

function captureDebugFrame() {
  const config = currentDebugConfig();
  const sourceWidth = debugVideo.videoWidth || config.width;
  const sourceHeight = debugVideo.videoHeight || Math.round(config.width * 0.5625);
  const targetWidth = Math.min(config.width, sourceWidth);
  const targetHeight = Math.max(1, Math.round((sourceHeight / sourceWidth) * targetWidth));

  debugCanvas.width = targetWidth;
  debugCanvas.height = targetHeight;
  const context = debugCanvas.getContext("2d");
  context.drawImage(debugVideo, 0, 0, targetWidth, targetHeight);
  return {
    dataUrl: debugCanvas.toDataURL("image/jpeg", 0.82),
    imageSize: [targetWidth, targetHeight],
  };
}

async function sendDebugFrame() {
  if (!debugStream || debugVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    return;
  }
  if (debugInFlight) {
    debugSkipped += 1;
    updateDebugCounters(debugLatency.textContent || "-");
    logDebug("skip", "previous request still in-flight, mimic Venom should_detect=false", {
      skipped: debugSkipped,
    });
    return;
  }

  const pipelineStarted = performance.now();
  const config = currentDebugConfig();
  const sourceTs = Date.now();
  const captureStarted = performance.now();
  const captured = captureDebugFrame();
  const captureMs = performance.now() - captureStarted;
  const payload = {
    session_id: config.sessionId,
    source_ts: sourceTs,
    image: captured.dataUrl,
    max_faces: config.maxFaces,
    return_face_image: config.returnFaceImage,
  };
  const payloadSummary = {
    endpoint: "POST /api/v1/frames/resolve",
    session_id: payload.session_id,
    source_ts: payload.source_ts,
    max_faces: payload.max_faces,
    return_face_image: payload.return_face_image,
    image_size: captured.imageSize,
    image_data_url_bytes: captured.dataUrl.length,
    venom_local_fps: config.fps,
    venom_interval_ms: config.intervalMs,
    venom_timeout_sec: config.timeoutSec,
  };
  debugPayloadJson.textContent = JSON.stringify(payloadSummary, null, 2);
  debugInFlight = true;
  const started = performance.now();
  logDebug("request", "FaceIdentityClient.resolve_frame payload", payloadSummary);
  try {
    const data = await postJson("/api/v1/frames/resolve", payload);
    const latency = Math.round(performance.now() - started);
    const pipelineMs = Math.round(performance.now() - pipelineStarted);
    debugRequests += 1;
    updateDebugCounters(latency);
    renderDebugResult(data, {
      sourceTs,
      sourceImage: captured.dataUrl,
      clientElapsedMs: latency,
      browserCaptureMs: captureMs,
      browserPipelineMs: pipelineMs,
      imageSize: captured.imageSize,
    });
    setDebugNotice("");
  } catch (error) {
    debugErrors += 1;
    updateDebugCounters("-");
    const message = explainCameraError(error);
    setDebugNotice(message, "error");
    logDebug("error", message, { name: error?.name, message: error?.message });
  } finally {
    debugInFlight = false;
  }
}

function renderDebugResult(data, context = {}) {
  debugRawJson.textContent = JSON.stringify(data, null, 2);
  const faces = Array.isArray(data.faces) ? data.faces : [];
  const timings = data.timings && typeof data.timings === "object" ? data.timings : {};
  if (Number.isFinite(context.browserCaptureMs)) {
    timings.browser_capture_ms = Number(context.browserCaptureMs.toFixed(2));
  }
  if (Number.isFinite(context.browserPipelineMs)) {
    timings.browser_pipeline_ms = context.browserPipelineMs;
  }
  const persons = facesToVenomPersons(faces, context.sourceTs, context.sourceImage);
  renderTimings(timings, context.clientElapsedMs);
  renderMatches(faces);
  updateFaceOverlay(faces, context.imageSize);
  debugPersonsJson.textContent = JSON.stringify(persons, null, 2);
  debugFaces.replaceChildren();

  if (!faces.length) {
    debugFaces.appendChild(card("<strong>未检测到人脸</strong><div class=\"meta\">可以调整摄像头角度、光照、FPS 或图片宽度。</div>"));
    logDebug("response", "FaceIdentity resolved no faces", {
      client_elapsed_ms: context.clientElapsedMs,
      timings,
    });
    return;
  }

  for (const face of faces) {
    const image = face.face_image || face.best_face_image || "";
    debugFaces.appendChild(
      card(`
        <div class="face-card">
          ${image ? `<img src="${escapeHtml(image)}" alt="face crop" />` : ""}
          <div>
            <strong>Track ${escapeHtml(face.track_id)} · ${escapeHtml(face.identity_status)}</strong>
            <div class="meta">
              person_id: ${escapeHtml(face.person_id || "unknown")}<br />
              name: ${escapeHtml(face.display_name || "-")}<br />
              confidence: ${escapeHtml(face.confidence)} · reason: ${escapeHtml(face.identity_reason)}<br />
              bbox: [${(face.bbox || []).map((item) => escapeHtml(item)).join(", ")}]<br />
              quality: ${escapeHtml(face.quality_score)} · best: ${escapeHtml(face.best_face_quality_score)} · detect: ${escapeHtml(face.detection_score)}<br />
              track_age: ${escapeHtml(face.track_age)}s · samples: ${escapeHtml(face.recognition_sample_count ?? "-")}
            </div>
          </div>
        </div>
      `),
    );
  }
  logDebug("response", "FaceIdentity resolved faces", {
    faces: faces.length,
    persons: persons.length,
    client_elapsed_ms: context.clientElapsedMs,
    timings,
    matches: faces.map((face) => matchSummary(face)),
  });
}

function updateFaceOverlay(faces, imageSize) {
  lastOverlayFaces = Array.isArray(faces) ? faces : [];
  lastOverlayImageSize = Array.isArray(imageSize) ? imageSize : null;
  requestAnimationFrame(() => renderFaceBoxes(lastOverlayFaces, lastOverlayImageSize));
}

function renderFaceBoxes(faces, imageSize) {
  const container = debugOverlayBoxes.parentElement;
  const rect = container?.getBoundingClientRect();
  const displayWidth = Math.round(rect?.width || debugVideo.clientWidth || 0);
  const displayHeight = Math.round(rect?.height || debugVideo.clientHeight || 0);
  debugOverlayBoxes.replaceChildren();

  if (!faces.length || !Array.isArray(imageSize) || imageSize.length < 2) {
    setOverlayStatus({ faces, imageSize, displaySize: [displayWidth, displayHeight], boxes: 0 });
    return;
  }

  const [imageWidth, imageHeight] = imageSize;
  if (!imageWidth || !imageHeight || !displayWidth || !displayHeight) {
    setOverlayStatus({ faces, imageSize, displaySize: [displayWidth, displayHeight], boxes: 0 });
    return;
  }

  const scale = Math.min(displayWidth / imageWidth, displayHeight / imageHeight);
  const offsetX = (displayWidth - imageWidth * scale) / 2;
  const offsetY = (displayHeight - imageHeight * scale) / 2;

  let boxes = 0;

  for (const face of faces) {
    const bbox = bbox4(face.bbox);
    if (bbox.length < 4) {
      continue;
    }
    const [x1, y1, x2, y2] = bbox;
    const left = offsetX + x1 * scale;
    const top = offsetY + y1 * scale;
    const width = Math.max(1, (x2 - x1) * scale);
    const height = Math.max(1, (y2 - y1) * scale);
    const status = String(face.identity_status || "unknown");
    const confidence = formatValue(face.confidence);
    const label = `${faceDisplayLabel(face)} · ${status} · ${confidence}`;
    const color = status === "confirmed" ? "#5eead4" : status === "candidate" ? "#facc15" : "#fb7185";
    debugOverlayBoxes.appendChild(createOverlayBox({
      left,
      top,
      width,
      height,
      label,
      color,
      bbox,
    }));
    boxes += 1;
  }
  setOverlayStatus({ faces, imageSize, displaySize: [displayWidth, displayHeight], boxes });
}

function faceDisplayLabel(face) {
  const personId = String(face.person_id || "").trim();
  const name = String(face.display_name || "").trim();

  if (name && personId) {
    return `${name} | ${personId}`;
  }
  return name || personId || `track_${face.track_id}`;
}

function createOverlayBox({ left, top, width, height, label, color, bbox }) {
  const box = document.createElement("div");
  box.className = "debug-bbox";
  box.style.left = `${left}px`;
  box.style.top = `${top}px`;
  box.style.width = `${width}px`;
  box.style.height = `${height}px`;
  box.style.borderColor = color;
  box.style.boxShadow = `0 0 0 1px ${color}, 0 0 18px rgba(0, 0, 0, 0.35)`;
  box.innerHTML = `
    <span style="background:${escapeHtml(color)}">${escapeHtml(label)}</span>
    <small>${escapeHtml(`[${bbox.map((item) => Math.round(item)).join(", ")}]`)}</small>
  `;
  return box;
}

function setOverlayStatus({ faces, imageSize, displaySize, boxes }) {
  const imageText = Array.isArray(imageSize) ? imageSize.join("x") : "-";
  const displayText = Array.isArray(displaySize) ? displaySize.join("x") : "-";
  debugOverlayStatus.textContent = `faces ${faces.length} · boxes ${boxes} · image ${imageText} · view ${displayText}`;
}

function renderTimings(timings, clientElapsedMs) {
  const rows = [
    ["browser_capture_ms", timings.browser_capture_ms],
    ["client_elapsed_ms", clientElapsedMs],
    ["browser_pipeline_ms", timings.browser_pipeline_ms],
    ["monitor_body_read_ms", timings.monitor_body_read_ms],
    ["monitor_upstream_ms", timings.monitor_upstream_ms],
    ["monitor_proxy_ms", timings.monitor_proxy_ms],
    ["monitor_request_bytes", timings.monitor_request_bytes],
    ["monitor_response_bytes", timings.monitor_response_bytes],
    ["api_handler_ms", timings.api_handler_ms],
    ["image_decode_ms", timings.image_decode_ms],
    ["service_resolve_ms", timings.service_resolve_ms],
    ["request_image_chars", timings.request_image_chars],
    ["detect_ms", timings.detect_ms],
    ["track_ms", timings.track_ms],
    ["embedding_ms", timings.embedding_ms],
    ["identity_ms", timings.identity_ms],
    ["detected_faces", timings.detected_faces],
    ["tracked_faces", timings.tracked_faces],
    ["recognized_tracks", timings.recognized_tracks],
    ["skipped_recognition_tracks", timings.skipped_recognition_tracks],
    ["raw_faces", timings.raw_faces],
    ["accepted_faces", timings.accepted_faces],
    ["reject_low_score", timings.reject_low_score],
    ["reject_small_face", timings.reject_small_face],
    ["reject_blur", timings.reject_blur],
  ];
  debugTimings.replaceChildren();
  for (const [key, value] of rows) {
    const row = document.createElement("div");
    row.className = "kv-row";
    row.innerHTML = `<span>${escapeHtml(key)}</span><strong>${escapeHtml(formatValue(value))}</strong>`;
    debugTimings.appendChild(row);
  }
  const details = Array.isArray(timings.face_quality_details) ? timings.face_quality_details : [];
  if (details.length) {
    const item = document.createElement("div");
    item.className = "quality-details";
    item.innerHTML = details
      .map((face) => `#${escapeHtml(face.index)} ${face.accepted ? "accepted" : `reject:${escapeHtml(face.reject_reason)}`} score=${escapeHtml(face.score)} width=${escapeHtml(face.width)} blur=${escapeHtml(face.blur)} quality=${escapeHtml(face.quality)}`)
      .join("<br />");
    debugTimings.appendChild(item);
  }
}

function renderMatches(faces) {
  debugMatches.replaceChildren();
  if (!faces.length) {
    debugMatches.appendChild(card("<strong>暂无命中</strong><div class=\"meta\">未检测到人脸或没有返回 faces。</div>"));
    return;
  }
  for (const face of faces) {
    const summary = matchSummary(face);
    debugMatches.appendChild(
      card(`
        <strong>Track ${escapeHtml(summary.track_id)} · ${escapeHtml(summary.status)}</strong>
        <div class="meta">
          raw person_id: ${escapeHtml(summary.raw_person_id || "-")}<br />
          venom bind person_id: ${escapeHtml(summary.venom_person_id || "-")}<br />
          confidence: ${escapeHtml(summary.confidence)} · reason: ${escapeHtml(summary.reason)}<br />
          candidate_hits: ${escapeHtml(summary.candidate_hits)} · confirm_hits: ${escapeHtml(summary.confirm_hits)} · vote_hits: ${escapeHtml(summary.vote_hits)}<br />
          vote_counts: ${escapeHtml(JSON.stringify(summary.vote_counts))}<br />
          register_allowed: ${escapeHtml(summary.register_allowed)}
        </div>
      `),
    );
  }
}

function matchSummary(face) {
  const rawPersonId = String(face.person_id || "").trim();
  const venomPersonId = isVenomPersonId(rawPersonId) ? rawPersonId : "";
  const status = String(face.identity_status || "unknown");
  const bindIdentity = Boolean(venomPersonId && MEMORY_BINDING_STATUSES.has(status));
  return {
    track_id: optionalInt(face.track_id, 0),
    status,
    reason: String(face.identity_reason || ""),
    raw_person_id: rawPersonId,
    venom_person_id: bindIdentity ? venomPersonId : "",
    confidence: optionalFloat(face.confidence, 0),
    candidate_hits: optionalInt(face.candidate_hits, 0),
    confirm_hits: optionalInt(face.confirm_hits, 0),
    vote_hits: optionalInt(face.identity_vote_hits, 0),
    vote_counts: face.identity_vote_counts || {},
    register_allowed: ["unknown", "candidate"].includes(status),
  };
}

function facesToVenomPersons(faces, sourceTs, sourceImage) {
  return faces
    .map((face) => faceToVenomPerson(face, sourceTs, sourceImage))
    .filter((person) => person.track_id > 0);
}

function faceToVenomPerson(face, sourceTs, sourceImage) {
  const trackId = optionalInt(face.track_id, 0);
  const bbox = bbox4(face.bbox);
  const status = String(face.identity_status || "unknown");
  const rawPersonId = String(face.person_id || "").trim();
  const personId = isVenomPersonId(rawPersonId) ? rawPersonId : "";
  const displayName = String(face.display_name || "").trim();
  const confidence = optionalFloat(face.confidence, 0);
  const qualityScore = optionalFloat(face.best_face_quality_score || face.quality_score, 0);
  const detectionScore = optionalFloat(face.detection_score, 0);
  const reason = String(face.identity_reason || "");
  const faceImage = face.best_face_image || face.face_image || "";
  const features = {
    face_bbox: bbox,
    face_quality_score: qualityScore,
    detection_score: detectionScore,
    face_description: "",
  };
  const bindIdentity = Boolean(personId && MEMORY_BINDING_STATUSES.has(status));
  const person = {
    ts: sourceTs,
    entity_type: "person",
    track_id: trackId,
    face_bbox: bbox,
    features,
    image: faceImage || sourceImage,
    face_image: faceImage,
    source_image: sourceImage,
    best_face_image: faceImage,
    best_face_quality_score: qualityScore,
    best_face_features: features,
    face_quality_score: qualityScore,
    face_quality_label: qualityLabel(qualityScore),
    identity: {
      person_id: bindIdentity ? personId : "",
      user_id: bindIdentity ? personId : "",
      display_name: displayName,
      status,
      reason,
      score: confidence,
    },
    identity_status: status,
    identity_reason: reason || (rawPersonId && !personId ? "invalid_person_id" : ""),
    register_allowed: ["unknown", "candidate"].includes(status),
    match_score: personId ? confidence : null,
    _last_seen: 0.0,
  };
  if (bindIdentity) {
    person.person_id = personId;
    person.user_id = personId;
  } else if (personId) {
    person.candidate_person_id = personId;
  }
  return person;
}

function isVenomPersonId(value) {
  return /^person_\d{4,}$/.test(String(value || ""));
}

function bbox4(value) {
  if (!Array.isArray(value) || value.length < 4) {
    return [];
  }
  return value.slice(0, 4).map((item) => optionalFloat(item, 0));
}

function optionalFloat(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function optionalInt(value, fallback = 0) {
  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function qualityLabel(score) {
  const normalized = score > 1 ? score / 100 : score;
  if (normalized >= 0.75) return "good";
  if (normalized >= 0.45) return "medium";
  return "bad";
}

function formatValue(value) {
  if (value === undefined || value === null || value === "") {
    return "-";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? value : value.toFixed(2);
  }
  return value;
}

function logDebug(type, message, details = {}) {
  console.log(`[venom-face-debug] ${type}: ${message}`, details);
  const item = document.createElement("div");
  item.className = `debug-log-item ${type}`;
  item.innerHTML = `
    <strong>${escapeHtml(new Date().toLocaleTimeString())} · ${escapeHtml(type)}</strong>
    <span>${escapeHtml(message)}</span>
    <code>${escapeHtml(JSON.stringify(details))}</code>
  `;
  debugLog.prepend(item);
  while (debugLog.children.length > 60) {
    debugLog.lastElementChild?.remove();
  }
}

function scheduleDebugLoop() {
  clearInterval(debugTimer);
  const config = currentDebugConfig();
  debugTimer = setInterval(sendDebugFrame, config.intervalMs);
  logDebug("config", "Venom sampling loop scheduled", {
    fps: config.fps,
    interval_ms: config.intervalMs,
    timeout_sec: config.timeoutSec,
    max_faces: config.maxFaces,
  });
}

async function startDebugMode() {
  debugStartBtn.disabled = true;
  debugState.textContent = "STARTING";
  setDebugNotice("正在打开浏览器摄像头，并按 Venom FaceDetector 方式调用 FaceIdentity。", "info");
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(explainCameraError());
    }
    debugStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: currentDebugConfig().width }, facingMode: "user" },
      audio: false,
    });
    debugVideo.srcObject = debugStream;
    await debugVideo.play();

    debugRequests = 0;
    debugSkipped = 0;
    debugErrors = 0;
    updateDebugCounters("-");
    renderDebugResult({ faces: [], timings: {} }, {
      sourceTs: Date.now(),
      sourceImage: "",
      clientElapsedMs: "-",
    });
    setRunningState(true);
    scheduleDebugLoop();
    await sendDebugFrame();
  } catch (error) {
    stopDebugMode();
    setDebugNotice(explainCameraError(error), "error");
  } finally {
    if (!debugStream) {
      debugStartBtn.disabled = false;
    }
  }
}

function stopDebugMode() {
  clearInterval(debugTimer);
  debugTimer = null;
  debugInFlight = false;
  if (debugStream) {
    for (const track of debugStream.getTracks()) {
      track.stop();
    }
  }
  debugStream = null;
  debugVideo.pause();
  debugVideo.srcObject = null;
  updateFaceOverlay([], null);
  setRunningState(false);
  logDebug("stop", "Venom debug client stopped", {
    requests: debugRequests,
    skipped: debugSkipped,
    errors: debugErrors,
  });
}

debugStartBtn.addEventListener("click", startDebugMode);
debugStopBtn.addEventListener("click", stopDebugMode);
debugVideo.addEventListener("loadedmetadata", () => {
  renderFaceBoxes(lastOverlayFaces, lastOverlayImageSize);
});
window.addEventListener("resize", () => {
  renderFaceBoxes(lastOverlayFaces, lastOverlayImageSize);
});
for (const input of [debugFps, debugTimeoutSec, debugMaxFaces]) {
  input.addEventListener("change", () => {
    if (debugStream) {
      scheduleDebugLoop();
    }
  });
}

setRunningState(false);
updateDebugCounters("-");
renderDebugResult({ faces: [], timings: {} }, {
  sourceTs: Date.now(),
  sourceImage: "",
  clientElapsedMs: "-",
  imageSize: null,
});
debugPayloadJson.textContent = JSON.stringify({
  endpoint: "POST /api/v1/frames/resolve",
  venom_defaults: {
    FACE_IDENTITY_LOCAL_FPS: 20,
    FACE_IDENTITY_TIMEOUT_SEC: 2.5,
    FACE_IDENTITY_MAX_FACES: 5,
  },
  payload_shape: ["session_id", "source_ts", "image", "max_faces", "return_face_image"],
}, null, 2);
logDebug("ready", "Venom FaceIdentity debug page initialized", {
  local_fps: 20,
  timeout_sec: 2.5,
  max_faces: 5,
});
