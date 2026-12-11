# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""One non-blocking media ingress boundary for WebSocket and WebRTC."""

from __future__ import annotations

from main_agent.contracts.session import SessionFeedback

import asyncio
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from backend.protocol.media import AudioChunk, VideoFrame


_DEFAULT_AUDIO_QUEUE_LIMIT = 64
_ORDERED_BURST_BEFORE_VIDEO = 4


@dataclass(frozen=True, slots=True)
class _IngressItem:
    kind: str
    client_id: str
    payload: Any
    source_ts_ms: int
    reason: str = ""
    queued_at: float = 0.0
    source: dict[str, Any] | None = None


class MediaIngress:
    """Admit media without waiting for CapturePort or Brain processing.

    Video is latest-value state. Audio and microphone controls share one
    bounded FIFO so a finalize boundary cannot overtake PCM received before
    it. A dedicated worker is the only code that calls the active
    ``capture_input`` and may therefore wait for downstream processing.
    """

    def __init__(self, runtime: Any, *, admit: Callable[[str, str], bool] | None = None,
                 source_provider: Callable[[str, str], dict[str, Any]] | None = None) -> None:
        self._runtime = runtime
        # Optional media-role admission gate (session binding table).  Applied
        # at the earliest shared ingress so WebSocket, WebRTC and local IPC
        # enforce the same single-source-per-role policy.
        self._admit = admit
        self._source_provider = source_provider or (lambda *_: {})
        self._audio_limit = _bounded_int(
            os.environ.get("VENOM_BACKEND_AUDIO_INGRESS_SIZE"),
            default=_DEFAULT_AUDIO_QUEUE_LIMIT,
            minimum=8,
            maximum=512,
        )
        self._ordered: deque[_IngressItem] = deque()
        self._audio_count = 0
        self._latest_video: _IngressItem | None = None
        self._ready = asyncio.Event()
        self._worker_task: asyncio.Task[None] | None = None
        self._closed = False
        self._ordered_streak = 0
        self._video_frames_offered = 0
        self._audio_packets_offered = 0
        self._video_frames_replaced = 0
        self._audio_packets_dropped = 0
        self._items_delivered = 0
        self._last_error = ""

    @property
    def available(self) -> bool:
        return (
            self._runtime.capture_input is not None
            and bool(getattr(self._runtime, "running", True))
            and not self._closed
        )

    def admits(self, client_id: str, kind: str) -> bool:
        return self._admit is None or self._admit(client_id, kind)

    async def start(self) -> None:
        self._closed = False
        self._ensure_worker()

    async def stop(self) -> None:
        self._closed = True
        self._ready.set()
        task, self._worker_task = self._worker_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._ordered.clear()
        self._audio_count = 0
        self._latest_video = None

    def offer_video(self, client_id: str, frame: VideoFrame) -> bool:
        if not self.available or not frame.data:
            return False
        if self._admit is not None and not self._admit(client_id, "image"):
            return False
        self._ensure_worker()
        self._runtime.media_client_ids.add(client_id)
        self._runtime.browser_preview_jpeg = frame.data
        self._runtime.browser_preview_revision += 1
        self._video_frames_offered += 1
        if self._latest_video is not None:
            self._video_frames_replaced += 1
        self._latest_video = _IngressItem(
            kind="video",
            source=self._source_provider(client_id, "image"),
            client_id=client_id,
            payload=frame,
            source_ts_ms=frame.source_ts_ms,
            queued_at=time.monotonic(),
        )
        self._ready.set()
        return True

    def offer_audio(self, client_id: str, chunk: AudioChunk) -> bool:
        if not self.available or not chunk.data:
            return False
        if self._admit is not None and not self._admit(client_id, "audio"):
            return False
        self._ensure_worker()
        self._runtime.media_client_ids.add(client_id)
        self._audio_packets_offered += 1
        duration_ms = len(chunk.data) * 1000 / (max(1, chunk.sample_rate) * 2)
        if duration_ms > 500 or chunk.capture_age_ms > 500:
            self._audio_packets_dropped += 1
            return False
        while self._audio_count and (
            sum(len(item.payload.data) * 1000 / (max(1, item.payload.sample_rate) * 2)
                for item in self._ordered if item.kind == "audio") + duration_ms > 500
        ):
            if not self._drop_oldest_audio():
                break
        if self._audio_count >= self._audio_limit and not self._drop_oldest_audio():
            self._audio_packets_dropped += 1
            return False
        self._ordered.append(_IngressItem(
            kind="audio",
            source=self._source_provider(client_id, "audio"),
            client_id=client_id,
            payload=chunk,
            source_ts_ms=chunk.source_ts_ms,
            queued_at=time.monotonic(),
        ))
        self._audio_count += 1
        self._ready.set()
        return True

    def offer_microphone_status(
        self,
        client_id: str,
        state: str,
        *,
        source_ts_ms: int,
        reason: str = "",
    ) -> bool:
        value = str(state or "").strip().lower()
        if not self.available or value not in {"active", "muted", "stopped", "error"}:
            return False
        if self._admit is not None and not self._admit(client_id, "audio"):
            return False
        self._ensure_worker()
        self._runtime.media_client_ids.add(client_id)
        self._ordered.append(_IngressItem(
            kind="microphone_status",
            client_id=client_id,
            payload=value,
            source_ts_ms=int(source_ts_ms or self._now_ms()),
            reason=str(reason or f"microphone_{value}"),
            queued_at=time.monotonic(),
        ))
        self._ready.set()
        return True

    def offer_finalize(self, client_id: str, reason: str) -> bool:
        accepted = self.offer_microphone_status(
            client_id,
            "stopped",
            source_ts_ms=self._now_ms(),
            reason=reason,
        )
        self._runtime.media_client_ids.discard(client_id)
        return accepted

    # Compatibility names retain the old surface while adopting non-blocking
    # admission semantics.
    def submit_video(self, client_id: str, frame: VideoFrame) -> bool:
        return self.offer_video(client_id, frame)

    async def submit_audio(self, client_id: str, chunk: AudioChunk) -> bool:
        return self.offer_audio(client_id, chunk)

    def submit_interactions(
        self,
        client_id: str,
        interactions: list[Any],
        *,
        source_ts_ms: int,
    ) -> bool:
        capture_input = self._runtime.capture_input
        if capture_input is None or not interactions:
            return False
        submit = getattr(capture_input, "submit_interactions", None)
        if not callable(submit):
            return False
        self._runtime.media_client_ids.add(client_id)
        submit(interactions, source_ts=source_ts_ms)
        return True

    def submit_body_state(
        self,
        client_id: str,
        state: str | dict[str, Any],
        *,
        source_ts_ms: int,
        device_id: str = "",
    ) -> bool:
        capture_input = self._runtime.capture_input
        value = state if isinstance(state, dict) else str(state or "").strip()
        if capture_input is None or not value:
            return False
        submit = getattr(capture_input, "submit_body_state", None)
        if not callable(submit):
            return False
        self._runtime.media_client_ids.add(client_id)
        submit(value, source_ts=source_ts_ms, **({"device_id": device_id} if device_id else {}))
        return True

    async def finalize_audio(self, client_id: str, reason: str) -> None:
        self.offer_finalize(client_id, reason)

    def snapshot(self) -> dict[str, Any]:
        oldest = self._ordered[0].queued_at if self._ordered else 0.0
        return {
            "audio_queue_size": self._audio_count,
            "ordered_queue_size": len(self._ordered),
            "audio_queue_limit": self._audio_limit,
            "latest_video_pending": self._latest_video is not None,
            "video_frames_offered": self._video_frames_offered,
            "audio_packets_offered": self._audio_packets_offered,
            "video_frames_replaced": self._video_frames_replaced,
            "audio_packets_dropped": self._audio_packets_dropped,
            "items_delivered": self._items_delivered,
            "oldest_ordered_age_ms": (
                round(max(0.0, time.monotonic() - oldest) * 1000)
                if oldest
                else 0
            ),
            "worker_alive": self._worker_task is not None and not self._worker_task.done(),
            "last_error": self._last_error,
        }

    def _ensure_worker(self) -> None:
        if self._closed:
            return
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.get_running_loop().create_task(
                self._worker_loop(),
                name="backend-media-ingress",
            )

    async def _worker_loop(self) -> None:
        while not self._closed:
            item = self._next_item()
            if item is None:
                self._ready.clear()
                item = self._next_item()
                if item is None:
                    await self._ready.wait()
                    continue
            try:
                await self._deliver(item)
                self._items_delivered += 1
                self._last_error = ""
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {str(exc)[:300]}"

    def _next_item(self) -> _IngressItem | None:
        if self._ordered and (
            self._latest_video is None
            or self._ordered_streak < _ORDERED_BURST_BEFORE_VIDEO
        ):
            self._ordered_streak += 1
            item = self._ordered.popleft()
            if item.kind == "audio":
                self._audio_count = max(0, self._audio_count - 1)
            return item
        if self._latest_video is not None:
            item, self._latest_video = self._latest_video, None
            self._ordered_streak = 0
            return item
        if self._ordered:
            self._ordered_streak += 1
            item = self._ordered.popleft()
            if item.kind == "audio":
                self._audio_count = max(0, self._audio_count - 1)
            return item
        return None

    async def _deliver(self, item: _IngressItem) -> None:
        capture_input = self._runtime.capture_input
        if capture_input is None:
            return
        if item.kind == "video":
            frame = item.payload
            feed_role = getattr(capture_input, "feed_role_image", None)
            if callable(feed_role):
                feed_role(frame.data, frame.source_ts_ms, source=item.source or {})
            else:
                capture_input.feed_jpeg_frame(frame.data, frame.source_ts_ms)
            return
        if item.kind == "audio":
            chunk = item.payload
            received_at = chunk.received_monotonic or item.queued_at
            if (time.monotonic() - received_at) * 1000 + chunk.capture_age_ms > 500:
                self._audio_packets_dropped += 1
                return
            timing = {
                **(item.source or {}),
                "received_monotonic": received_at,
                "capture_age_ms": chunk.capture_age_ms,
                "capture_epoch": chunk.capture_epoch,
                "audio_sequence": chunk.sequence,
            }
            await capture_input.submit_audio_frame(
                chunk.data,
                sample_rate=chunk.sample_rate,
                source_ts=chunk.source_ts_ms,
                **({"metadata": timing} if getattr(capture_input, "supports_audio_timing", False) else {}),
            )
            return
        if item.kind != "microphone_status":
            return
        submit_status = getattr(capture_input, "submit_microphone_status", None)
        if callable(submit_status):
            submit_status(str(item.payload), source_ts=item.source_ts_ms)
        elif self._runtime.agent_session is not None and item.payload in {
            "muted",
            "stopped",
            "error",
        }:
            await self._runtime.agent_session.feedback(SessionFeedback("speech_boundary", {"reason": item.reason}))


    def _drop_oldest_audio(self) -> bool:
        for index, item in enumerate(self._ordered):
            if item.kind != "audio":
                continue
            del self._ordered[index]
            self._audio_count = max(0, self._audio_count - 1)
            self._audio_packets_dropped += 1
            return True
        return False

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)


def _bounded_int(
    value: str | None,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    try:
        parsed = int(value or "")
    except ValueError:
        return default
    return max(minimum, min(maximum, parsed))
