# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Non-blocking Agent output routing with one sender per client."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from backend.protocol.device import device_output_payload


_LATEST_ONLY_TYPES = {"status", "face_overlay"}

# Already-synthesised speech: ``audio_chunk`` for browsers and the
# ``media_packet`` form produced by ``device_output_payload`` for devices.  A
# backlog of these means the client is behind the live conversation, so the
# stale head is worth less than the fresh tail and may be evicted.  Every other
# payload carries dialogue or control semantics and must be delivered in order.
_DROPPABLE_STREAM_TYPES = {"audio_chunk", "media_packet"}


class _ClientOutboundChannel:
    """Reliable FIFO plus conflated presentation state for one client.

    Capacity is accounted per lane so that a slow consumer degrades instead of
    being disconnected: queued speech is evicted oldest-first, presentation
    state keeps only its newest value, and only a backlog of must-deliver
    control payloads is treated as a genuinely failed connection.
    """

    def __init__(
        self,
        *,
        reliable_limit: int,
        on_stream_drop: Callable[[], None] | None = None,
    ) -> None:
        self.reliable_limit = max(16, int(reliable_limit))
        self.stream_limit = self.reliable_limit
        self.reliable: deque[dict[str, Any]] = deque()
        self.latest: dict[str, dict[str, Any]] = {}
        self.ready = asyncio.Event()
        self.task: asyncio.Task[None] | None = None
        self.closed = False
        self.close_scheduled = False
        self.latest_replaced = 0
        self.max_reliable_depth = 0
        self.last_send_ms = 0.0
        self.last_error = ""
        self.stream_queued = 0
        self.control_queued = 0
        self.stream_dropped = 0
        self.stream_congested = False
        self._on_stream_drop = on_stream_drop

    def offer(
        self,
        payload: dict[str, Any],
        *,
        category_type: str | None = None,
    ) -> bool:
        if self.closed:
            return False
        payload_type = category_type or str(payload.get("type") or "")
        latest_key = _latest_key(payload, payload_type=payload_type)
        if latest_key is not None:
            if latest_key in self.latest:
                self.latest_replaced += 1
            self.latest[latest_key] = payload
            self.ready.set()
            return True
        if payload_type == "stop_audio":
            # Barging in supersedes queued speech, so the purge here is
            # interrupt semantics rather than congestion loss and is not
            # counted as a drop.
            self._purge_streams(str(payload.get("session_id") or ""))
            self.reliable.appendleft(payload)
            self.control_queued += 1
            self.ready.set()
            return True
        if payload_type in _DROPPABLE_STREAM_TYPES:
            if self.stream_queued >= self.stream_limit:
                self._evict_oldest_stream()
            self.reliable.append(payload)
            self.stream_queued += 1
        else:
            if self.control_queued >= self.reliable_limit:
                self.closed = True
                self.ready.set()
                return False
            self.reliable.append(payload)
            self.control_queued += 1
        self.max_reliable_depth = max(
            self.max_reliable_depth,
            len(self.reliable),
        )
        self.ready.set()
        return True

    async def get(self) -> dict[str, Any] | None:
        while True:
            if self.reliable:
                payload = self.reliable.popleft()
                self._release(payload)
                return payload
            if self.latest:
                key = next(iter(self.latest))
                return self.latest.pop(key)
            if self.closed:
                return None
            self.ready.clear()
            if self.reliable or self.latest or self.closed:
                continue
            await self.ready.wait()

    def close(self) -> None:
        self.closed = True
        self.reliable.clear()
        self.latest.clear()
        self.stream_queued = 0
        self.control_queued = 0
        self.stream_congested = False
        self.ready.set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "reliable_queue_size": len(self.reliable),
            "reliable_queue_limit": self.reliable_limit,
            "latest_queue_size": len(self.latest),
            "latest_replaced": self.latest_replaced,
            "max_reliable_depth": self.max_reliable_depth,
            "last_send_ms": round(self.last_send_ms, 2),
            "last_error": self.last_error,
            "stream_queued": self.stream_queued,
            "stream_queue_limit": self.stream_limit,
            "control_queued": self.control_queued,
            "stream_dropped": self.stream_dropped,
            "stream_congested": self.stream_congested,
        }

    def _purge_streams(self, session_id: str = "") -> None:
        self.reliable = deque(
            item
            for item in self.reliable
            if str(item.get("type") or "") not in _DROPPABLE_STREAM_TYPES
            or (session_id and str(item.get("session_id") or "default") != session_id)
        )
        self.stream_queued = sum(str(item.get("type") or "") in _DROPPABLE_STREAM_TYPES for item in self.reliable)
        self.stream_congested = False

    def _evict_oldest_stream(self) -> None:
        for index, item in enumerate(self.reliable):
            if str(item.get("type") or "") not in _DROPPABLE_STREAM_TYPES:
                continue
            del self.reliable[index]
            self.stream_queued = max(0, self.stream_queued - 1)
            self.stream_dropped += 1
            if not self.stream_congested:
                self.stream_congested = True
                if self._on_stream_drop is not None:
                    self._on_stream_drop()
            return

    def _release(self, payload: dict[str, Any]) -> None:
        if str(payload.get("type") or "") in _DROPPABLE_STREAM_TYPES:
            self.stream_queued = max(0, self.stream_queued - 1)
            if self.stream_queued == 0:
                self.stream_congested = False
            return
        self.control_queued = max(0, self.control_queued - 1)


class OutputRouter:
    def __init__(
        self,
        runtime: Any,
        websocket_connections: Any,
        webrtc_manager: Any,
        *,
        emit: Callable[[str, dict[str, Any]], None],
        is_device_client: Callable[[str], bool] | None = None,
        browser_playback_enabled: Callable[[], bool] | None = None,
        device_output_allowed: Callable[[str], bool] | None = None,
        has_registered_devices: Callable[[], bool] | None = None,
        sessions: Any | None = None,
        primary_for_session: Callable[[str, str], bool] | None = None,
    ) -> None:
        self.runtime = runtime
        self.websocket_connections = websocket_connections
        self.webrtc_manager = webrtc_manager
        self.emit = emit
        self.is_device_client = is_device_client or (lambda _client_id: False)
        self.browser_playback_enabled = browser_playback_enabled or (lambda: True)
        self.device_output_allowed = device_output_allowed or (lambda _client_id: True)
        self.has_registered_devices = has_registered_devices or (lambda: False)
        self._reliable_limit = _bounded_int(
            os.environ.get("VENOM_BACKEND_OUTPUT_QUEUE_SIZE"),
            default=128,
            minimum=16,
            maximum=1024,
        )
        self._channels: dict[Any, _ClientOutboundChannel] = {}
        self._slow_clients_dropped = 0
        self.sessions = sessions
        self.primary_for_session = primary_for_session
        self._audio_recipients: dict[tuple[str, str], set[Any]] = {}
        self._browser_playback_overrides: dict[Any, bool] = {}

    def set_browser_playback(self, ws: Any, enabled: bool) -> None:
        self._browser_playback_overrides[ws] = enabled
        client_id = self.runtime.client_ids.get(ws, "")
        if not enabled:
            channel = self._channels.get(ws)
            if channel is not None:
                channel._purge_streams()
            if client_id:
                self.webrtc_manager.clear_audio(client_id)

    def enqueue(self, ws: Any, payload: dict[str, Any]) -> None:
        if not self._channel_for(ws).offer(payload):
            raise RuntimeError("client output queue closed")

    def clear_session(self, session_id: str) -> None:
        for channel in self._channels.values():
            channel._purge_streams(session_id)
        self._audio_recipients = {key: value for key, value in self._audio_recipients.items() if key[0] != session_id}

    async def send_json(self, ws: Any, payload: dict[str, Any]) -> None:
        await self.websocket_connections.send_json(ws, payload)

    def disconnect(self, ws: Any) -> None:
        for recipients in self._audio_recipients.values():
            recipients.discard(ws)
        self._browser_playback_overrides.pop(ws, None)
        channel = self._channels.pop(ws, None)
        if channel is None:
            return
        channel.close()
        task = channel.task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def stop(self) -> None:
        self._audio_recipients.clear()
        self._browser_playback_overrides.clear()
        channels, self._channels = list(self._channels.items()), {}
        tasks: list[asyncio.Task[Any]] = []
        for _ws, channel in channels:
            channel.close()
            if channel.task is not None and not channel.task.done():
                channel.task.cancel()
                tasks.append(channel.task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _audio_chunk_send_event(
        self,
        payload: dict[str, Any],
        client_id: str,
    ) -> None:
        if payload.get("type") != "audio_chunk":
            return
        text = str(payload.get("text") or "")
        self.emit(
            "ws_audio_chunk_send",
            {
                "client_id": client_id,
                "task_id": str(payload.get("task_id") or ""),
                "index": payload.get("index"),
                "text": text,
                "text_len": len(text),
                "text_hash": _short_hash(text),
            },
        )

    async def _send_to_client(
        self,
        ws: Any,
        payload: dict[str, Any],
    ) -> bool:
        if self.sessions is not None and not self.sessions.accepts_output(payload):
            return True
        payload = {key: value for key, value in payload.items() if not key.startswith("_session_")}
        client_id = self.runtime.client_ids.get(ws, "")
        payload_type = str(payload.get("type") or "")
        is_device = bool(client_id and self.is_device_client(client_id))
        if self.primary_for_session is None and self._skip_browser_speech(payload_type, is_device=is_device, ws=ws):
            return True
        # Explicit browser playback uses the existing WS audio player, whose
        # queue can be stopped immediately by the local settings switch.
        if payload_type == "audio_chunk" and client_id and not is_device and ws not in self._browser_playback_overrides:
            try:
                if await self.webrtc_manager.enqueue_audio(
                    client_id,
                    str(payload.get("audio_base64") or ""),
                ):
                    self._audio_chunk_send_event(payload, client_id)
                    return True
            except Exception as exc:
                self.emit(
                    "webrtc_audio_fallback",
                    {"client_id": client_id, "error": str(exc)},
                )
        elif payload_type == "stop_audio" and client_id:
            self.webrtc_manager.clear_audio(client_id)
        encoded = json.dumps(payload, ensure_ascii=False)
        sent = await self.websocket_connections.send_payload(
            ws,
            payload,
            encoded=encoded,
        )
        if sent:
            self._audio_chunk_send_event(payload, client_id)
        return sent

    def _skip_browser_speech(self, payload_type: str, *, is_device: bool, ws: Any = None) -> bool:
        if payload_type not in {"audio_chunk", "stop_audio"}:
            return False
        if ws in self._browser_playback_overrides:
            return payload_type == "audio_chunk" and not self._browser_playback_overrides[ws]
        if is_device:
            return False
        return self.has_registered_devices() or not bool(self.browser_playback_enabled())

    async def broadcast(self, payload: dict[str, Any]) -> None:
        """Queue output for each client without waiting for network writes."""

        if self.sessions is not None and not self.sessions.accepts_output(payload):
            return
        payload_type = str(payload.get("type") or "")
        sid = str(payload.get("session_id") or "default")
        text_output = payload_type == "reply" or (
            payload_type == "agent_activity" and payload.get("kind") == "speak"
        )
        body = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
        task = str(payload.get("task_id") or body.get("task_id") or "")
        recipients = set().union(*(value for key, value in self._audio_recipients.items()
                                   if key[0] == sid and (not task or key[1] == task)))
        for ws in list(self.runtime.clients):
            client_id = self.runtime.client_ids.get(ws, "")
            if (self.sessions is not None and payload.get("session_id")
                    and not self.sessions.subscribed(client_id, str(payload["session_id"]))
                    and not (payload_type in {"stop_audio", "audio_end"} and ws in recipients)):
                continue
            is_device = bool(client_id and self.is_device_client(client_id))
            monitor_playback = self._browser_playback_overrides.get(ws) is True
            if self.primary_for_session is not None and text_output:
                if not (self.primary_for_session(client_id, sid) or monitor_playback):
                    continue
            if self.primary_for_session is not None and payload_type in {"audio_chunk", "stop_audio", "audio_end"}:
                primary = self.primary_for_session(client_id, sid)
                if payload_type == "audio_chunk":
                    if not (primary or monitor_playback) or self._browser_playback_overrides.get(ws) is False:
                        continue
                elif not (ws in recipients or primary or monitor_playback):
                    continue
            elif is_device and payload_type in {"audio_chunk", "stop_audio", "audio_end"} and not monitor_playback and not self.device_output_allowed(client_id):
                continue
            if self.primary_for_session is None and self._skip_browser_speech(
                str(payload.get("type") or ""),
                is_device=is_device,
                ws=ws,
            ):
                continue
            client_payload = device_output_payload(payload) if is_device else payload
            if "_session_generation" in payload:
                client_payload = {**client_payload, "_session_generation": payload["_session_generation"]}
            channel = self._channel_for(ws)
            if channel.offer(
                client_payload,
                category_type=str(payload.get("type") or ""),
            ):
                if payload_type == "audio_chunk":
                    self._audio_recipients.setdefault((sid, task), set()).add(ws)
                continue
            if channel.close_scheduled:
                continue
            # Reached only when must-deliver control payloads pile up: queued
            # speech is evicted instead of refused, so a full control lane means
            # the client has stopped draining anything at all.
            channel.close_scheduled = True
            self._slow_clients_dropped += 1
            self.emit(
                "output_client_overflow",
                {
                    "client_id": client_id,
                    "queue_limit": channel.reliable_limit,
                    "lane": "control",
                    "stream_dropped": channel.stream_dropped,
                },
            )
            asyncio.create_task(
                self._close_slow_client(ws, channel),
                name=f"output-close-slow-{client_id or 'client'}",
            )
        if payload_type == "stop_audio":
            self._audio_recipients = {key: value for key, value in self._audio_recipients.items()
                                      if key[0] != sid or (task and key[1] != task)}

    def snapshot(self) -> dict[str, Any]:
        snapshots = [channel.snapshot() for channel in self._channels.values()]
        return {
            "client_channels": len(snapshots),
            "slow_clients_dropped": self._slow_clients_dropped,
            "max_reliable_queue_size": max(
                (item["reliable_queue_size"] for item in snapshots),
                default=0,
            ),
            "max_send_ms": max(
                (item["last_send_ms"] for item in snapshots),
                default=0.0,
            ),
            "latest_replaced": sum(item["latest_replaced"] for item in snapshots),
            "stream_payloads_dropped": sum(
                item["stream_dropped"] for item in snapshots
            ),
            "congested_clients": sum(
                1 for item in snapshots if item["stream_congested"]
            ),
        }

    def _channel_for(self, ws: Any) -> _ClientOutboundChannel:
        channel = self._channels.get(ws)
        if channel is not None:
            return channel
        channel = _ClientOutboundChannel(
            reliable_limit=self._reliable_limit,
            on_stream_drop=lambda: self._report_stream_congestion(ws),
        )
        self._channels[ws] = channel
        client_id = self.runtime.client_ids.get(ws, "")
        channel.task = asyncio.create_task(
            self._sender_loop(ws, channel),
            name=f"output-sender-{client_id or id(ws)}",
        )
        return channel

    async def _sender_loop(
        self,
        ws: Any,
        channel: _ClientOutboundChannel,
    ) -> None:
        try:
            while True:
                payload = await channel.get()
                if payload is None:
                    return
                started = time.perf_counter()
                if not await self._send_to_client(ws, payload):
                    channel.last_error = "client send failed"
                    return
                channel.last_send_ms = (time.perf_counter() - started) * 1000
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            channel.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            if self._channels.get(ws) is channel:
                self._channels.pop(ws, None)
            channel.close()
            if ws in self.runtime.clients and channel.last_error:
                try:
                    await asyncio.wait_for(ws.close(code=1011, reason="output send failed"), timeout=5.0)
                except Exception:
                    pass
                self.websocket_connections.remove(ws)

    def _report_stream_congestion(self, ws: Any) -> None:
        """Announce one congestion episode, not one event per dropped payload.

        Emitting per drop would write into the same observer buffer the event
        bridge drains, so a congested client could amplify its own backlog.
        """

        channel = self._channels.get(ws)
        self.emit(
            "output_stream_congested",
            {
                "client_id": self.runtime.client_ids.get(ws, ""),
                "stream_queue_limit": (
                    channel.stream_limit if channel is not None else 0
                ),
                "stream_dropped": (
                    channel.stream_dropped if channel is not None else 0
                ),
            },
        )

    async def _close_slow_client(
        self,
        ws: Any,
        channel: _ClientOutboundChannel,
    ) -> None:
        if self._channels.get(ws) is not channel:
            return
        channel.last_error = "reliable output queue overflow"
        try:
            await asyncio.wait_for(ws.close(code=1013, reason="output consumer is too slow"), timeout=5.0)
        except Exception:
            pass
        self.disconnect(ws)
        self.websocket_connections.remove(ws)


def _latest_key(
    payload: dict[str, Any],
    *,
    payload_type: str | None = None,
) -> str | None:
    payload_type = payload_type or str(payload.get("type") or "")
    if payload_type in _LATEST_ONLY_TYPES:
        return payload_type
    if payload_type == "perception":
        event_type = str(payload.get("event_type") or "")
        body = payload.get("payload")
        body = body if isinstance(body, dict) else {}
        if event_type == "realtime_asr_result" and not bool(body.get("is_final")):
            return "perception:asr_partial"
    return None


def _short_hash(text: str) -> str:
    encoded = str(text or "").encode("utf-8", errors="ignore")
    return hashlib.sha256(encoded, usedforsecurity=False).hexdigest()[:12]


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
