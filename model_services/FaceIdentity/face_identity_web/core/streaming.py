# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import cv2
import numpy as np
from fastapi import WebSocket

if TYPE_CHECKING:
    from .service import RealtimeFaceService


logger = logging.getLogger(__name__)
_HEADER_LENGTH = struct.Struct(">I")


class StreamProtocolError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EncodedFrame:
    frame_id: int
    source_ts: int
    jpeg: bytes
    sent_at_ms: int = 0
    received_at: float = field(default_factory=time.monotonic)


@dataclass
class StreamState:
    stream_key: str
    client_id: str
    session_id: str
    connection_id: str
    websocket: WebSocket
    connected_at: float = field(default_factory=time.monotonic)
    last_activity_at: float = field(default_factory=time.monotonic)
    pending_latest: EncodedFrame | None = None
    in_flight: bool = False
    enqueued: bool = False
    last_received_frame_id: int = 0
    last_processed_frame_id: int = 0
    received_frames: int = 0
    processed_frames: int = 0
    overwritten_frames: int = 0
    stale_frames: int = 0
    error_frames: int = 0
    pending_dropped_frames: int = 0
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_result: dict | None = None


def encode_frame_packet(metadata: dict[str, Any], jpeg: bytes) -> bytes:
    header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    return _HEADER_LENGTH.pack(len(header)) + header + bytes(jpeg)


def decode_frame_packet(packet: bytes, *, max_image_bytes: int) -> EncodedFrame:
    if len(packet) < _HEADER_LENGTH.size:
        raise StreamProtocolError("INVALID_FRAME", "missing frame header")
    (header_length,) = _HEADER_LENGTH.unpack_from(packet)
    header_end = _HEADER_LENGTH.size + header_length
    if header_length <= 0 or header_end > len(packet):
        raise StreamProtocolError("INVALID_FRAME", "invalid frame header length")
    try:
        metadata = json.loads(packet[_HEADER_LENGTH.size:header_end])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StreamProtocolError("INVALID_FRAME", "invalid frame metadata") from exc
    if not isinstance(metadata, dict) or metadata.get("type") != "frame":
        raise StreamProtocolError("INVALID_FRAME", "frame metadata type is required")
    try:
        frame_id = int(metadata["frame_id"])
        source_ts = int(metadata["source_ts"])
        sent_at_ms = int(metadata.get("sent_at_ms") or 0)
    except (KeyError, TypeError, ValueError) as exc:
        raise StreamProtocolError("INVALID_FRAME", "invalid frame_id or source_ts") from exc
    if frame_id <= 0 or source_ts <= 0:
        raise StreamProtocolError("INVALID_FRAME", "frame_id and source_ts must be positive")
    jpeg = bytes(packet[header_end:])
    if not jpeg:
        raise StreamProtocolError("INVALID_FRAME", "empty JPEG payload")
    if len(jpeg) > max_image_bytes:
        raise StreamProtocolError("FRAME_TOO_LARGE", "JPEG payload exceeds configured limit")
    return EncodedFrame(
        frame_id=frame_id,
        source_ts=source_ts,
        jpeg=jpeg,
        sent_at_ms=sent_at_ms,
    )


class FaceStreamManager:
    def __init__(
        self,
        service: RealtimeFaceService,
        *,
        max_workers: int = 2,
        max_connections: int = 32,
        max_image_bytes: int = 2 * 1024 * 1024,
        max_frame_age_ms: int = 500,
        inference_timeout_sec: float = 2.5,
        session_idle_ttl_sec: float = 30.0,
    ) -> None:
        self.service = service
        self.max_workers = max(1, int(max_workers))
        self.max_connections = max(1, int(max_connections))
        self.max_image_bytes = max(1024, int(max_image_bytes))
        self.max_frame_age_ms = max(0, int(max_frame_age_ms))
        self.inference_timeout_sec = max(0.1, float(inference_timeout_sec))
        self.session_idle_ttl_sec = max(0.0, float(session_idle_ttl_sec))
        self._streams: dict[str, StreamState] = {}
        self._stream_locks: dict[str, asyncio.Lock] = {}
        self._ready: asyncio.Queue[str] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._cleanup_tasks: dict[str, asyncio.Task[None]] = {}
        self._closed = False
        self._started_at = time.monotonic()

    async def start(self) -> None:
        if self._workers:
            return
        self._closed = False
        self._workers = [
            asyncio.create_task(self._worker(index), name=f"face-stream-worker-{index}")
            for index in range(self.max_workers)
        ]

    async def close(self) -> None:
        self._closed = True
        workers, self._workers = self._workers, []
        for worker in workers:
            worker.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        cleanup_tasks, self._cleanup_tasks = list(self._cleanup_tasks.values()), {}
        for task in cleanup_tasks:
            task.cancel()
        if cleanup_tasks:
            await asyncio.gather(*cleanup_tasks, return_exceptions=True)
        streams, self._streams = list(self._streams.values()), {}
        self._stream_locks.clear()
        for state in streams:
            try:
                await state.websocket.close(code=1001, reason="service stopping")
            except Exception:
                pass

    async def register(
        self,
        websocket: WebSocket,
        *,
        client_id: str,
        session_id: str,
    ) -> StreamState:
        client_id = _clean_identifier(client_id, "client_id")
        session_id = _clean_identifier(session_id, "session_id")
        stream_key = f"{client_id}:{session_id}"
        cleanup = self._cleanup_tasks.pop(stream_key, None)
        if cleanup is not None:
            cleanup.cancel()
        existing = self._streams.get(stream_key)
        if existing is None and len(self._streams) >= self.max_connections:
            raise StreamProtocolError("SERVER_OVERLOADED", "maximum connections reached")
        state = StreamState(
            stream_key=stream_key,
            client_id=client_id,
            session_id=session_id,
            connection_id=uuid4().hex,
            websocket=websocket,
        )
        self._stream_locks.setdefault(stream_key, asyncio.Lock())
        self._streams[stream_key] = state
        if existing is not None:
            await self._send_error(existing, "STREAM_REPLACED", "stream replaced by a new connection", True)
            try:
                await existing.websocket.close(code=4001, reason="stream replaced")
            except Exception:
                pass
        return state

    async def unregister(self, state: StreamState) -> None:
        current = self._streams.get(state.stream_key)
        if current is state:
            self._streams.pop(state.stream_key, None)
            state.pending_latest = None
            cleanup = self._cleanup_tasks.pop(state.stream_key, None)
            if cleanup is not None:
                cleanup.cancel()
            self._cleanup_tasks[state.stream_key] = asyncio.create_task(
                self._drop_session_after_ttl(state.stream_key),
                name=f"face-stream-cleanup-{state.stream_key}",
            )

    def offer(self, state: StreamState, frame: EncodedFrame) -> None:
        current = self._streams.get(state.stream_key)
        if current is not state:
            raise StreamProtocolError("STREAM_REPLACED", "stream connection is no longer active")
        if frame.frame_id <= state.last_received_frame_id:
            state.stale_frames += 1
            raise StreamProtocolError("STALE_FRAME", "frame_id is not newer than the current frame")
        state.last_received_frame_id = frame.frame_id
        state.last_activity_at = time.monotonic()
        state.received_frames += 1
        if state.pending_latest is not None:
            state.overwritten_frames += 1
            state.pending_dropped_frames += 1
        state.pending_latest = frame
        self._enqueue_if_ready(state)

    async def send_error(
        self,
        state: StreamState,
        code: str,
        message: str,
        retryable: bool = False,
        frame: EncodedFrame | None = None,
    ) -> None:
        await self._send_error(state, code, message, retryable, frame=frame)

    def snapshot(self) -> dict[str, Any]:
        return {
            "running": bool(self._workers) and not self._closed,
            "uptime_sec": round(time.monotonic() - self._started_at, 1),
            "max_inference_workers": self.max_workers,
            "busy_workers": sum(1 for state in self._streams.values() if state.in_flight),
            "connections": len(self._streams),
            "ready_streams": self._ready.qsize(),
            "streams": [
                {
                    "client_id": state.client_id,
                    "session_id": state.session_id,
                    "received_frames": state.received_frames,
                    "processed_frames": state.processed_frames,
                    "overwritten_frames": state.overwritten_frames,
                    "stale_frames": state.stale_frames,
                    "error_frames": state.error_frames,
                    "last_received_frame_id": state.last_received_frame_id,
                    "last_processed_frame_id": state.last_processed_frame_id,
                    "in_flight": state.in_flight,
                    "has_pending": state.pending_latest is not None,
                }
                for state in self._streams.values()
            ],
        }

    def _enqueue_if_ready(self, state: StreamState) -> None:
        if state.pending_latest is None or state.in_flight or state.enqueued or self._closed:
            return
        state.enqueued = True
        self._ready.put_nowait(state.stream_key)

    async def _worker(self, _index: int) -> None:
        while True:
            stream_key = await self._ready.get()
            try:
                state = self._streams.get(stream_key)
                if state is None:
                    continue
                state.enqueued = False
                if state.in_flight or state.pending_latest is None:
                    continue
                frame = state.pending_latest
                state.pending_latest = None
                dropped_before_processing = state.pending_dropped_frames
                state.pending_dropped_frames = 0
                state.in_flight = True
                await self._process(state, frame, dropped_before_processing)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Face stream worker failed stream_key=%s", stream_key)
            finally:
                state = self._streams.get(stream_key)
                if state is not None:
                    state.in_flight = False
                    self._enqueue_if_ready(state)
                self._ready.task_done()

    async def _drop_session_after_ttl(self, stream_key: str) -> None:
        try:
            if self.session_idle_ttl_sec:
                await asyncio.sleep(self.session_idle_ttl_sec)
            if stream_key not in self._streams:
                self.service.drop_session(stream_key)
                self._stream_locks.pop(stream_key, None)
        except asyncio.CancelledError:
            raise
        finally:
            current = self._cleanup_tasks.get(stream_key)
            if current is asyncio.current_task():
                self._cleanup_tasks.pop(stream_key, None)

    async def _process(
        self,
        state: StreamState,
        frame: EncodedFrame,
        dropped_before_processing: int,
    ) -> None:
        lock = self._stream_locks.setdefault(state.stream_key, asyncio.Lock())
        async with lock:
            await self._process_locked(
                state,
                frame,
                dropped_before_processing,
            )

    async def _process_locked(
        self,
        state: StreamState,
        frame: EncodedFrame,
        dropped_before_processing: int,
    ) -> None:
        queue_ms = (time.monotonic() - frame.received_at) * 1000
        if self.max_frame_age_ms and queue_ms > self.max_frame_age_ms:
            state.stale_frames += 1
            await self._send_error(
                state,
                "STALE_FRAME",
                "frame exceeded server queue max_frame_age_ms",
                True,
                frame=frame,
            )
            return
        started = time.perf_counter()
        inference = asyncio.create_task(
            asyncio.to_thread(self._resolve, state.stream_key, frame)
        )
        try:
            result = await asyncio.wait_for(
                asyncio.shield(inference),
                timeout=self.inference_timeout_sec,
            )
        except asyncio.TimeoutError:
            state.error_frames += 1
            await self._send_error(
                state,
                "INFERENCE_FAILED",
                "inference timeout",
                True,
                frame=frame,
            )
            # Python cannot cancel work already running in a thread. Keep this
            # worker and stream occupied until it exits so a timed-out frame
            # cannot race a newer frame while updating the same tracker.
            await asyncio.gather(inference, return_exceptions=True)
            return
        except Exception as exc:
            state.error_frames += 1
            logger.exception("Face stream inference failed stream_key=%s", state.stream_key)
            await self._send_error(
                state,
                "INFERENCE_FAILED",
                f"{type(exc).__name__}: {str(exc)[:200]}",
                True,
                frame=frame,
            )
            return
        current = self._streams.get(state.stream_key)
        if current is not state:
            return
        state.processed_frames += 1
        state.last_processed_frame_id = frame.frame_id
        timings = result.setdefault("timings", {})
        timings["queue_ms"] = round(queue_ms, 2)
        timings["total_ms"] = round((time.perf_counter() - started) * 1000 + queue_ms, 2)
        payload = {
            "type": "face_result",
            "frame_id": frame.frame_id,
            "source_ts": frame.source_ts,
            "dropped_before_processing": dropped_before_processing,
            **result,
        }
        async with state.send_lock:
            state.last_result = payload
            await state.websocket.send_json(payload)

    def _resolve(self, stream_key: str, frame: EncodedFrame) -> dict[str, Any]:
        decode_started = time.perf_counter()
        array = np.frombuffer(frame.jpeg, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        decode_ms = (time.perf_counter() - decode_started) * 1000
        if image is None:
            raise ValueError("invalid JPEG")
        result = self.service.resolve_frame(
            image,
            session_id=stream_key,
            source_ts=frame.source_ts,
            return_face_image=False,
        )
        result.setdefault("timings", {})["decode_ms"] = round(decode_ms, 2)
        return result

    async def _send_error(
        self,
        state: StreamState,
        code: str,
        message: str,
        retryable: bool,
        *,
        frame: EncodedFrame | None = None,
    ) -> None:
        try:
            async with state.send_lock:
                payload = {
                        "type": "error",
                        "code": code,
                        "retryable": retryable,
                        "message": message,
                    }
                if frame is not None:
                    payload["frame_id"] = frame.frame_id
                    payload["source_ts"] = frame.source_ts
                await state.websocket.send_json(payload)
        except Exception:
            logger.debug("Unable to send stream error", exc_info=True)


def _clean_identifier(value: str, field_name: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or len(cleaned) > 120:
        raise StreamProtocolError("INVALID_HELLO", f"invalid {field_name}")
    if any(character in cleaned for character in (":", "\x00", "\r", "\n")):
        raise StreamProtocolError("INVALID_HELLO", f"invalid {field_name}")
    return cleaned
