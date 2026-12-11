/* Copyright 2026 OPPO - Licensed under the Apache License, Version 2.0. */

const JPEG_QUALITY = 0.75;
// Preserve the phone's 1080p selection. Reducing its long edge to 1280
// makes distant faces too small for identity matching, even when the
// preview and resolution selector still show 1080p.
const MAX_UPLOAD_EDGE = 1920;

export function uploadFrameSize(width, height) {
  const sourceWidth = Math.max(1, Number(width) || 1);
  const sourceHeight = Math.max(1, Number(height) || 1);
  const scale = Math.min(1, MAX_UPLOAD_EDGE / Math.max(sourceWidth, sourceHeight));
  return {
    width: Math.max(1, Math.round(sourceWidth * scale)),
    height: Math.max(1, Math.round(sourceHeight * scale)),
  };
}

export function webcodecsCameraSupported() {
  return typeof MediaStreamTrackProcessor !== 'undefined'
    && typeof VideoFrame !== 'undefined'
    && typeof OffscreenCanvas !== 'undefined';
}

export function startWebCodecsCapture(track, onFrame, shouldEncode = () => true) {
  if (!webcodecsCameraSupported() || !track || track.readyState !== 'live') {
    return null;
  }

  let processor;
  try {
    processor = new MediaStreamTrackProcessor({ track, maxBufferSize: 1 });
  } catch (error) {
    return null;
  }

  let closed = false;
  let canvas = null;
  let context = null;
  const reader = processor.readable.getReader();

  function ensureContext(width, height) {
    if (!canvas || canvas.width !== width || canvas.height !== height) {
      canvas = new OffscreenCanvas(width, height);
      context = canvas.getContext('2d');
    }
    return context;
  }

  async function pump() {
    while (true) {
      if (closed) break;
      let frame;
      try {
        const next = await reader.read();
        if (next.done) break;
        frame = next.value;
      } catch (error) {
        break;
      }

      if (closed) {
        frame.close();
        break;
      }
      try {
        if (!shouldEncode()) continue;
        const sourceWidth = frame.displayWidth || frame.codedWidth || 640;
        const sourceHeight = frame.displayHeight || frame.codedHeight || 480;
        const { width, height } = uploadFrameSize(sourceWidth, sourceHeight);
        const ctx = ensureContext(width, height);
        if (!ctx) {
          continue;
        }
        ctx.drawImage(frame, 0, 0, width, height);
        // VideoFrame.timestamp is a media-clock (microseconds), not wall
        // clock. Use Date.now() so video source_ts stays on the same epoch
        // as the JSON audio path; otherwise A/V timestamps desync.
        const sourceTs = Date.now();
        frame.close();
        frame = null;
        const blob = await canvas.convertToBlob({
          type: 'image/jpeg',
          quality: JPEG_QUALITY,
        });
        if (!blob || closed) continue;
        const bytes = new Uint8Array(await blob.arrayBuffer());
        if (!closed && bytes.byteLength > 0) {
          onFrame(bytes, sourceTs);
        }
      } catch (error) {
        // Ignore per-frame encode failures; the legacy JPEG path stays as
        // fallback and this loop simply skips the corrupted frame.
      } finally {
        frame?.close();
      }
    }
  }

  pump();

  return {
    close() {
      if (closed) return;
      closed = true;
      try {
        reader.cancel();
      } catch (error) {
        // Reader may already be released.
      }
    },
  };
}
