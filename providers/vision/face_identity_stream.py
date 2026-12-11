# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import socket
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from .face_identity_config import face_identity_url


logger = logging.getLogger(__name__)
ResultCallback = Callable[[dict[str, Any], Any], Any]
FACE_RESULT_TIMEOUT_SEC = 0.5
_HEADER_LENGTH = struct.Struct(">I")


def encode_frame_packet(metadata: dict[str, Any], jpeg: bytes) -> bytes:
    header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    return _HEADER_LENGTH.pack(len(header)) + header + bytes(jpeg)


@dataclass
class _PendingFrame:
    frame_id: int
    source_ts: int
    jpeg: bytes
    context: Any
    offered_at: float = field(default_factory=time.perf_counter)
    send_started_at: float = 0.0
    send_completed_at: float = 0.0


@dataclass
class _StreamConnection:
    session_id: str
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    pending_latest: _PendingFrame | None = None
    sent_frames: OrderedDict[int, _PendingFrame] = field(default_factory=OrderedDict)
    next_frame_id: int = 0
    task: asyncio.Task[None] | None = None
    closed: bool = False
    transport_dropped_frames: int = 0
    last_error_log_at: float = 0.0
    available: bool | None = None
    callback_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    last_completed: _PendingFrame | None = None
    expiry_handles: dict[int, asyncio.TimerHandle] = field(default_factory=dict)


class FaceIdentityStreamClient:
    """Persistent V2 client that uploads frames independently of results."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        client_id: str | None = None,
        on_result: ResultCallback | None = None,
        open_timeout_sec: float = 5.0,
        reconnect_delay_sec: float = 0.5,
        max_message_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        base_url = (
            base_url
            or face_identity_url(websocket=True)
        )
        self.websocket_url = _websocket_url(base_url)
        self.client_id = (
            client_id
            or os.environ.get("FACE_IDENTITY_CLIENT_ID")
            or f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"
        )
        self.open_timeout_sec = max(0.5, float(open_timeout_sec))
        self.reconnect_delay_sec = max(0.05, float(reconnect_delay_sec))
        self.max_message_bytes = max(1024, int(max_message_bytes))
        self._on_result = on_result
        self._streams: dict[str, _StreamConnection] = {}
        self._closed = False

    def set_result_callback(self, callback: ResultCallback | None) -> None:
        self._on_result = callback

    def offer_frame(
        self,
        image: bytes,
        *,
        session_id: str,
        source_ts: int,
        context: Any = None,
    ) -> int:
        if self._closed:
            raise RuntimeError("FaceIdentityStreamClient is closed")
        loop = asyncio.get_running_loop()
        cleaned_session_id = str(session_id or "").strip()
        if not cleaned_session_id:
            raise ValueError("session_id is required")
        state = self._streams.get(cleaned_session_id)
        if state is None:
            state = _StreamConnection(session_id=cleaned_session_id)
            self._streams[cleaned_session_id] = state
        state.next_frame_id += 1
        frame_id = state.next_frame_id
        pending = _PendingFrame(
            frame_id=frame_id,
            source_ts=int(source_ts),
            jpeg=bytes(image),
            context=context,
        )
        state.expiry_handles[frame_id] = loop.call_later(
            FACE_RESULT_TIMEOUT_SEC, self._expire_frame, state, frame_id,
        )
        if state.available is False:
            self._schedule_unavailable(
                state,
                pending,
                error_type="ConnectionUnavailable",
                error="FaceIdentity V2 stream is disconnected",
            )
        else:
            if state.pending_latest is not None:
                state.transport_dropped_frames += 1
                self._schedule_unavailable(state, state.pending_latest,
                    error_type="FrameSuperseded", error="A newer frame replaced the unsent frame")
            state.pending_latest = pending
            state.wake.set()
            if state.task is None or state.task.done():
                state.task = loop.create_task(
                    self._run_stream(state),
                    name=f"face-identity-stream-{cleaned_session_id}",
                )
        return frame_id

    def _expire_frame(self, state: _StreamConnection, frame_id: int) -> None:
        state.expiry_handles.pop(frame_id, None)
        frame = state.sent_frames.pop(frame_id, None)
        if state.pending_latest is not None and state.pending_latest.frame_id == frame_id:
            frame, state.pending_latest = state.pending_latest, None
        if state.last_completed is not None and state.last_completed.frame_id == frame_id:
            state.last_completed = None
        if frame is not None and not self._closed and not state.closed:
            self._schedule_unavailable(state, frame, error_type="TimeoutError",
                                       error="FaceIdentity result exceeded 500ms")

    async def close(self) -> None:
        self._closed = True
        states, self._streams = list(self._streams.values()), {}
        tasks = []
        for state in states:
            state.closed = True
            for handle in state.expiry_handles.values():
                handle.cancel()
            state.expiry_handles.clear()
            state.pending_latest = None
            state.sent_frames.clear()
            state.last_completed = None
            state.wake.set()
            if state.task is not None:
                state.task.cancel()
                tasks.append(state.task)
            for task in tuple(state.callback_tasks):
                task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_stream(self, state: _StreamConnection) -> None:
        from websockets.asyncio.client import connect

        while not self._closed and not state.closed:
            try:
                async with connect(
                    self.websocket_url,
                    open_timeout=self.open_timeout_sec,
                    max_size=self.max_message_bytes,
                    ping_interval=20,
                    ping_timeout=20,
                ) as websocket:
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "hello",
                                "protocol_version": 2,
                                "client_id": self.client_id,
                                "session_id": state.session_id,
                            }
                        )
                    )
                    hello = json.loads(
                        await asyncio.wait_for(
                            websocket.recv(),
                            timeout=self.open_timeout_sec,
                        )
                    )
                    if hello.get("type") != "hello_ack":
                        raise RuntimeError(
                            f"FaceIdentity V2 handshake failed: {hello}"
                        )
                    state.available = True
                    sender = asyncio.create_task(self._send_loop(state, websocket))
                    receiver = asyncio.create_task(
                        self._receive_loop(state, websocket)
                    )
                    done, pending = await asyncio.wait(
                        (sender, receiver),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for task in done:
                        task.result()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._closed or state.closed:
                    return
                state.available = False
                failed_frame = self._take_latest_unresolved(state)
                if failed_frame is not None:
                    await self._emit_unavailable(
                        failed_frame,
                        error_type=type(exc).__name__,
                        error=str(exc)[:300],
                    )
                now = time.monotonic()
                if now - state.last_error_log_at >= 5.0:
                    state.last_error_log_at = now
                    logger.warning(
                        "FaceIdentity V2 stream disconnected session_id=%s; "
                        "error=%s: %s; retrying in %.2fs",
                        state.session_id,
                        type(exc).__name__,
                        str(exc)[:200],
                        self.reconnect_delay_sec,
                    )
                await asyncio.sleep(self.reconnect_delay_sec)

    async def _send_loop(self, state: _StreamConnection, websocket: Any) -> None:
        while not self._closed and not state.closed:
            await state.wake.wait()
            state.wake.clear()
            pending = state.pending_latest
            state.pending_latest = None
            if pending is None:
                continue
            remaining = FACE_RESULT_TIMEOUT_SEC - (time.perf_counter() - pending.offered_at)
            if remaining <= 0:
                self._expire_frame(state, pending.frame_id)
                self._schedule_unavailable(state, pending, error_type="TimeoutError",
                                           error="FaceIdentity result exceeded 500ms")
                continue
            metadata = {
                "type": "frame",
                "frame_id": pending.frame_id,
                "source_ts": pending.source_ts,
            }
            pending.send_started_at = time.perf_counter()
            # Register before send: a response can arrive while send is draining.
            state.sent_frames[pending.frame_id] = pending
            await asyncio.wait_for(websocket.send(encode_frame_packet(metadata, pending.jpeg)), remaining)
            pending.send_completed_at = time.perf_counter()
            if state.pending_latest is not None:
                state.wake.set()

    async def _receive_loop(self, state: _StreamConnection, websocket: Any) -> None:
        async for message in websocket:
            if isinstance(message, bytes):
                continue
            payload = json.loads(message)
            if not isinstance(payload, dict):
                continue
            received_at = time.perf_counter()
            payload["_client_received_at"] = received_at
            if payload.get("type") == "error":
                logger.warning(
                    "FaceIdentity V2 error session_id=%s code=%s message=%s",
                    state.session_id,
                    payload.get("code"),
                    payload.get("message"),
                )
                frame_id = int(payload.get("frame_id") or 0)
                failed_frame = state.sent_frames.pop(frame_id, None)
                if failed_frame is not None:
                    await self._emit_unavailable(
                        failed_frame,
                        error_type=str(payload.get("code") or "FaceIdentityError"),
                        error=str(payload.get("message") or "")[:300],
                    )
                continue
            if payload.get('type') == 'identity_updated':
                previous = state.last_completed
                if (previous is not None and previous.frame_id == int(payload.get('frame_id') or 0)
                        and received_at - previous.offered_at <= FACE_RESULT_TIMEOUT_SEC
                        and int(payload.get("source_ts") or 0) == previous.source_ts and self._on_result):
                    result = self._on_result(payload, previous.context)
                    if inspect.isawaitable(result):
                        await result
                continue
            if payload.get("type") != "face_result":
                continue
            frame_id = int(payload.get("frame_id") or 0)
            completed_frame = state.sent_frames.pop(frame_id, None)
            callback = self._on_result
            if callback is None or completed_frame is None:
                continue
            if (received_at - completed_frame.offered_at > FACE_RESULT_TIMEOUT_SEC
                    or int(payload.get("source_ts") or 0) != completed_frame.source_ts):
                self._schedule_unavailable(state, completed_frame, error_type="FrameExpiredOrMismatched",
                                           error="FaceIdentity result expired or does not match the capture")
                continue
            state.last_completed = completed_frame
            timings = payload.setdefault("timings", {})
            if isinstance(timings, dict):
                client_elapsed_ms = (
                    received_at - completed_frame.offered_at
                ) * 1000
                client_pending_ms = max(
                    0.0,
                    (
                        completed_frame.send_started_at
                        - completed_frame.offered_at
                    ) * 1000,
                )
                websocket_send_ms = max(
                    0.0,
                    (
                        (completed_frame.send_completed_at or received_at)
                        - completed_frame.send_started_at
                    ) * 1000,
                )
                response_wait_ms = max(
                    0.0,
                    (
                        received_at - (completed_frame.send_completed_at or received_at)
                    ) * 1000,
                )
                server_total_ms = timings.get("total_ms")
                non_server_ms = (
                    max(0.0, client_elapsed_ms - float(server_total_ms))
                    if isinstance(server_total_ms, (int, float))
                    else client_pending_ms + websocket_send_ms
                )
                network_dispatch_ms = (
                    max(0.0, response_wait_ms - float(server_total_ms))
                    if isinstance(server_total_ms, (int, float))
                    else response_wait_ms
                )
                timings.update(
                    {
                        "client_elapsed_ms": round(client_elapsed_ms, 2),
                        "client_pending_ms": round(client_pending_ms, 2),
                        "websocket_send_ms": round(websocket_send_ms, 2),
                        "response_wait_ms": round(response_wait_ms, 2),
                        "network_dispatch_ms": round(network_dispatch_ms, 2),
                        "non_server_ms": round(non_server_ms, 2),
                    }
                )
            result = callback(payload, completed_frame.context)
            if inspect.isawaitable(result):
                await result

    def _take_latest_unresolved(
        self,
        state: _StreamConnection,
    ) -> _PendingFrame | None:
        candidates = list(state.sent_frames.values())
        if state.pending_latest is not None:
            candidates.append(state.pending_latest)
        state.sent_frames.clear()
        state.pending_latest = None
        state.wake.clear()
        latest = max(candidates, key=lambda item: item.frame_id) if candidates else None
        for frame in candidates:
            if frame is not latest:
                self._schedule_unavailable(state, frame, error_type="ConnectionUnavailable",
                                           error="FaceIdentity V2 stream is disconnected")
        return latest

    def _schedule_unavailable(
        self,
        state: _StreamConnection,
        frame: _PendingFrame,
        *,
        error_type: str,
        error: str,
    ) -> None:
        task = asyncio.create_task(
            self._emit_unavailable(
                frame,
                error_type=error_type,
                error=error,
            ),
            name=f"face-identity-unavailable-{state.session_id}-{frame.frame_id}",
        )
        state.callback_tasks.add(task)
        task.add_done_callback(state.callback_tasks.discard)

    async def _emit_unavailable(
        self,
        frame: _PendingFrame,
        *,
        error_type: str,
        error: str,
    ) -> None:
        callback = self._on_result
        if callback is None or frame.context is None:
            return
        payload = {
            "type": "face_result",
            "frame_id": frame.frame_id,
            "source_ts": frame.source_ts,
            "faces": [],
            "face_status": "unavailable",
            "annotation_age_ms": 0,
            "error_type": error_type,
            "error": error,
        }
        try:
            result = callback(payload, frame.context)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.debug("FaceIdentity unavailable callback failed", exc_info=True)


def _websocket_url(base_url: str) -> str:
    parsed = urlsplit(str(base_url).rstrip("/"))
    if parsed.scheme not in {"http", "https", "ws", "wss"}:
        raise ValueError("FaceIdentity service URL must use http, https, ws, or wss")
    scheme = "wss" if parsed.scheme in {"https", "wss"} else "ws"
    path = parsed.path.rstrip("/") + "/api/v2/face-stream"
    return urlunsplit((scheme, parsed.netloc, path, "", ""))
