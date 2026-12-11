# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Read-only HTTP preview from the backend's active media ingress."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse


def create_media_router(
    runtime: Any,
    *,
    effective_video_source: Callable[[], str],
    preview_interval_sec: float = 0.2,
) -> APIRouter:
    router = APIRouter(prefix="/media")

    async def empty_stream():
        if False:
            yield b""

    def active_capture_port():
        bindings = runtime.agent_bindings
        if bindings is None:
            return None
        return next((port for port in bindings.capture_ports
                     if hasattr(port, "latest_jpeg")), None)

    async def frame_stream(capture, interval_sec):
        last_jpeg = None
        while runtime.running:
            if active_capture_port() is not capture:
                return
            jpeg = capture.latest_jpeg
            if jpeg and jpeg is not last_jpeg:
                last_jpeg = jpeg
                yield mjpeg_frame(jpeg)
            await asyncio.sleep(interval_sec)

    @router.get("/video/feed")
    async def active_video_feed(fps: float | None = None) -> StreamingResponse:
        capture = active_capture_port()
        if capture is None or not runtime.running:
            return StreamingResponse(empty_stream(), status_code=404)
        interval = preview_interval_sec
        if fps is not None:
            interval = max(preview_interval_sec, 1.0 / max(0.2, min(5.0, float(fps))))
        return StreamingResponse(
            frame_stream(capture, interval),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                     "Pragma": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router


async def browser_frame_stream(
    runtime: Any,
    *,
    effective_video_source: Callable[[], str],
    preview_interval_sec: float = 0.2,
):
    """Expose browser-uploaded frames without opening another capture source."""
    last_revision = -1
    while runtime.running and effective_video_source() == "browser":
        jpeg = runtime.browser_preview_jpeg
        revision = runtime.browser_preview_revision
        if jpeg and revision != last_revision:
            last_revision = revision
            yield mjpeg_frame(jpeg)
        await asyncio.sleep(preview_interval_sec)


def mjpeg_frame(jpeg: bytes) -> bytes:
    return (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
        + jpeg
        + b"\r\n"
    )
