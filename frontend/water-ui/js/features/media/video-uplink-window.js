/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

// bufferedAmount does not include bytes already handed to TCP. Receipt
// acknowledgements bound those frames too, even on a slow mobile uplink.
export class VideoUplinkWindow {
  constructor({ maxPending = 2, timeoutMs = 5000 } = {}) {
    this.maxPending = maxPending;
    this.timeoutMs = timeoutMs;
    this.pending = new Map();
  }

  reset() { this.pending.clear(); }

  canSend() { return this.pending.size < this.maxPending; }

  sent(id, now) { this.pending.set(id, now); }

  acknowledge(id) { return this.pending.delete(id); }

  timedOut(now) {
    const oldest = this.pending.values().next();
    return !oldest.done && now - oldest.value >= this.timeoutMs;
  }
}

export function videoPacketFits(bufferedBytes, jpegBytes) {
  const packetBytes = jpegBytes + 9;
  // One detailed 1080p JPEG may exceed the soft watermark by itself.
  // Allow it when the socket is empty, but retain the hard memory bound.
  return jpegBytes > 0 && bufferedBytes + packetBytes <= 2 * 1024 * 1024
    && (bufferedBytes === 0 || bufferedBytes + packetBytes <= 256 * 1024);
}
