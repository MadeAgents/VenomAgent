/* Copyright 2026 OPPO
 * SPDX-License-Identifier: Apache-2.0 */

/* Browser device endpoint for venom-device/1; the UI remains in water-ui. */
const PROTOCOL = 'venom-device/1';
let channel = null;
let retry = null;
let registration = null;

export function browserDeviceId() {
  const key = 'venom.device.instance';
  let id = sessionStorage.getItem(key);
  if (!id) {
    const token = typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : Array.from(crypto.getRandomValues(new Uint32Array(4)), value => value.toString(16)).join('-');
    id = `browser-${token}`;
    sessionStorage.setItem(key, id);
  }
  return id;
}

export function browserDeclaration(id = browserDeviceId()) {
  return { protocol: PROTOCOL, type: 'device_register', device: {
    device_id: id, profile: 'browser', device_type: 'browser', version: '1',
    manifest: {
      perception: { 'perception.image': 'browser.camera', 'perception.audio': 'browser.microphone', 'perception.text': 'browser.text_input' },
      control: {}, output: { 'output.audio': 'browser.audio_playback', 'output.text': 'browser.text_display' },
    },
    tools: [], manuals: [], identity: { prompt: '通过浏览器摄像头与麦克风感知现场，通过扬声器与屏幕回应。' },
    media: { streams: [
      { id: 'camera', direction: 'device_to_venom', kind: 'video', encoding: 'jpeg' },
      { id: 'microphone', direction: 'device_to_venom', kind: 'audio', encoding: 'pcm_s16le', sample_rate: 16000, channels: 1 },
      { id: 'speaker', direction: 'venom_to_device', kind: 'audio', encoding: 'wav' },
    ] },
  } };
}

export function connectBrowserDevice() {
  if (channel && channel.readyState <= WebSocket.OPEN) return registration;
  if (retry) clearTimeout(retry);
  const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const connection = new WebSocket(`${scheme}//${location.host}/ws/device/${encodeURIComponent(browserDeviceId())}`);
  channel = connection;
  let accept;
  let fail;
  registration = new Promise((resolve, reject) => { accept = resolve; fail = reject; });
  const timeout = setTimeout(() => connection.close(4001, 'device_registration_timeout'), 10000);
  connection.onopen = () => connection.send(JSON.stringify(browserDeclaration()));
  connection.onmessage = event => {
    let message;
    try { message = JSON.parse(event.data); } catch { return; }
    if (message.type === 'device_registered') {
      clearTimeout(timeout);
      if (message.ok) accept();
      else { fail(new Error(message.reason || 'device_registration_rejected')); connection.close(); }
    }
    if (message.type === 'tool_call') {
      connection.send(JSON.stringify({ protocol: PROTOCOL, type: 'tool_result', call_id: message.call_id,
        ok: false, error: 'unknown_device_tool', device_confirmed: true }));
    }
  };
  connection.onclose = () => {
    clearTimeout(timeout);
    fail(new Error('device_channel_closed'));
    if (channel !== connection) return;
    channel = null;
    registration = null;
    retry = setTimeout(() => connectBrowserDevice().catch(() => {}), 2000);
  };
  return registration;
}

export function browserMediaHello() {
  return { protocol: PROTOCOL, type: 'media_hello', device_id: browserDeviceId(),
    sdk_id: 'browser', session_id: 'default', caps: { output_audio: true } };
}

export function normalizeDeviceOutput(message) {
  if (message.type === 'media_stop') {
    return [{ type: 'stop_audio', session_id: message.session_id, payload: message }];
  }
  if (message.type !== 'media_packet') return [message];
  return (message.streams || []).filter(stream => stream.kind === 'audio').map(stream => ({
    ...stream, type: 'audio_chunk', audio_base64: stream.data, session_id: message.session_id,
    streaming: stream.streaming ?? message.streaming,
  }));
}
