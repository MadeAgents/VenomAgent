# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Consume decoded WebRTC tracks and submit normalized media."""

from __future__ import annotations

import asyncio
import os
from typing import Any, Awaitable, Callable

from backend.protocol.media import AudioChunk, VideoFrame
from backend.transports.webrtc.session_clock import SessionClock


EventCallback = Callable[[str, dict[str, Any]], None]


async def consume_video_track(
    track: Any,
    *,
    client_id: str,
    ingress: Any,
    clock: SessionClock,
    emit: EventCallback | None = None,
) -> None:
    import cv2

    quality = max(30, min(95, int(os.environ.get("WEBRTC_JPEG_QUALITY", "80"))))
    max_fps = max(1.0, min(30.0, float(os.environ.get("WEBRTC_VIDEO_FPS", "25"))))
    min_interval_ms = int(1000 / max_fps)
    last_submitted_ms = 0
    received = submitted = dropped = 0
    try:
        while True:
            av_frame = await track.recv()
            received += 1
            if hasattr(ingress, "admits") and not ingress.admits(client_id, "image"):
                dropped += 1
                continue
            source_ts_ms = clock.normalize(av_frame.pts, av_frame.time_base)
            if source_ts_ms - last_submitted_ms < min_interval_ms:
                dropped += 1
                continue
            image = av_frame.to_ndarray(format="bgr24")
            ok, encoded = await asyncio.to_thread(
                cv2.imencode,
                ".jpg",
                image,
                [int(cv2.IMWRITE_JPEG_QUALITY), quality],
            )
            if not ok:
                dropped += 1
                continue
            frame = VideoFrame(bytes(encoded), source_ts_ms, "webrtc")
            if ingress.offer_video(client_id, frame):
                submitted += 1
                last_submitted_ms = source_ts_ms
    finally:
        if emit is not None:
            emit("webrtc_video_track_closed", {
                "client_id": client_id,
                "received_frames": received,
                "submitted_frames": submitted,
                "dropped_frames": dropped,
            })


async def consume_audio_track(
    track: Any,
    *,
    client_id: str,
    ingress: Any,
    clock: SessionClock,
    emit: EventCallback | None = None,
) -> None:
    from av import AudioResampler

    resampler = AudioResampler(format="s16", layout="mono", rate=16_000)
    received = submitted = 0
    try:
        while True:
            av_frame = await track.recv()
            received += 1
            if hasattr(ingress, "admits") and not ingress.admits(client_id, "audio"):
                continue
            source_ts_ms = clock.normalize(av_frame.pts, av_frame.time_base)
            for normalized in resampler.resample(av_frame):
                pcm = normalized.to_ndarray().tobytes()
                if not pcm:
                    continue
                accepted = ingress.offer_audio(
                    client_id,
                    AudioChunk(pcm, 16_000, source_ts_ms, "webrtc"),
                )
                submitted += int(accepted)
    finally:
        ingress.offer_finalize(client_id, "webrtc_audio_track_closed")
        if emit is not None:
            emit("webrtc_audio_track_closed", {
                "client_id": client_id,
                "received_frames": received,
                "submitted_chunks": submitted,
            })
