# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from dataclasses import replace
from decimal import ROUND_DOWN, Decimal
from typing import Any, AsyncIterator, Callable
from uuid import uuid4

from main_agent.contracts import CaptureEvent
from main_agent.perception.location import NavigationContextBuffer
from main_agent.memory.objects.config import load_object_config

from main_agent.tools.navigation_error import NAVIGATION_STUCK_MESSAGE


class DeviceCapturePort:
    """Session capture fed by registered device media over the backend protocol."""

    def __init__(
        self,
        *,
        session_id: str = "default",
        source_kind: str = "device",
        camera_enabled: bool = True,
        state_provider=None,
        audio_sample_rate: int = 16_000,
        max_queue_size: int = 256,
        drop_oldest_audio_on_full: bool = True,
        ignored_interaction_gestures: frozenset[str] | set[str] = frozenset(),
    ) -> None:
        self._session_id = session_id
        self._source_kind = source_kind
        self._role_sources: dict[str, dict[str, Any]] = {}
        self._binding_state: dict[str, Any] = {}
        self._camera_enabled = camera_enabled
        self._microphone_enabled = True
        self._state_provider = state_provider
        self._barriers = {}
        self.resource_id = "camera"
        self._audio_sample_rate = int(audio_sample_rate)
        self._closed = False
        self._sequence = 0
        self._max_audio_queue_size = max(1, int(max_queue_size))
        self._drop_oldest_audio_on_full = bool(drop_oldest_audio_on_full)
        self._ignored_interaction_gestures = frozenset(
            str(gesture) for gesture in ignored_interaction_gestures
        )
        self._audio_slots = asyncio.Semaphore(self._max_audio_queue_size)
        # Audio and controls share one ordered FIFO so a microphone control
        # cannot overtake the PCM packets that arrived before it.
        self._pending: deque[CaptureEvent] = deque()
        self._latest_image_event: CaptureEvent | None = None
        self._ready = asyncio.Event()
        self._latest_jpeg: bytes | None = None
        self._latest_jpeg_source_ts: int | None = None
        self._latest_audio_level = 0.0
        self._speaker_playing = False
        self._speaker_playback_id = ""
        self._frames_received = 0
        self._audio_chunks_received = 0
        self._audio_packets_dropped = 0
        self._last_media_at_ms = 0
        self._body_state = ""
        self._body_state_raw: dict[str, Any] | None = None
        self._device_body_states: dict[str, str] = {}
        self._device_state_raw: dict[str, Any] = {}
        self._nav_stuck_devices: set[str] = set()
        self._execution_state: dict[str, Any] | None = None
        self._execution_states: dict[str, dict[str, Any]] = {}
        self._capture_generation = uuid4().hex
        self._uwb_raw: dict[str, Any] | None = None
        self._uwb_received_at_ms = 0
        self._location = NavigationContextBuffer(load_object_config(), f"{self._source_kind}:{self._session_id}")

    @property
    def source_id(self) -> str:
        return self._session_id

    @property
    def latest_jpeg(self) -> bytes | None:
        return self._latest_jpeg

    def latest_frame(self) -> dict[str, Any] | None:
        """Latest camera JPEG plus the last known camera ``source_ts``.

        ``source_ts`` is only the timestamp that arrived with a JPEG packet.
        Missing packet timestamps keep the previous camera value; they never
        fall back to wall-clock capture time.
        """
        if not self._latest_jpeg:
            return None
        return {
            "jpeg": self._latest_jpeg,
            "source_ts": self._latest_jpeg_source_ts,
        }

    def latest_execution_state(self) -> dict[str, Any] | None:
        """Structured execution evidence, independent of model-facing text."""
        if self._closed or self._execution_state is None:
            return None
        return {**self._execution_state,
                "code_status": dict(self._execution_state["code_status"])}

    def body_state(self) -> str:
        provider_state = self._state_provider() if self._state_provider else ""
        speaker = "扬声器正在说话" if self._speaker_playing else "扬声器未在说话"
        unavailable = ", ".join(role for role, value in self._binding_state.get("bindings", {}).items()
                                if value.get("status") == "degraded")
        return "; ".join(str(part) for part in (self._body_state, provider_state, speaker,
                         f"设备能力暂不可用: {unavailable}" if unavailable else "") if part)

    def set_bindings(self, snapshot: dict[str, Any]) -> None:
        self._binding_state = snapshot

    def latest_uwb(self) -> dict[str, Any] | None:
        """Return a timestamped sensor sample for motion safety checks.

        Freshness uses the host receive time of the body_state packet. Device
        ``timestamp_ms`` can lag the packet by ~1s on robot-mobile and must not
        poison the age check via ``min(host, device)``.
        """
        if not isinstance(self._uwb_raw, dict):
            return None
        return {
            **self._uwb_raw,
            "received_at_ms": int(self._uwb_received_at_ms or 0),
        }

    # ------------------------------------------------------------------
    # input_bridge surface (called by MediaIngress from /ws handlers)
    # ------------------------------------------------------------------
    def feed_jpeg_frame(self, jpeg_bytes: bytes, source_ts: int | None = None) -> None:
        if self._closed or not self._camera_enabled or not jpeg_bytes:
            return
        payload = jpeg_bytes if isinstance(jpeg_bytes, bytes) else bytes(jpeg_bytes)
        self._latest_jpeg = payload
        camera_ts = _camera_source_ts(source_ts)
        if camera_ts is not None:
            self._latest_jpeg_source_ts = camera_ts
        self._frames_received += 1
        self._last_media_at_ms = int(source_ts or _now_ms())
        self._submit(
            "image",
            {"encoding": "jpeg", "data": payload, "received_monotonic": time.perf_counter()},
            source_ts,
        )

    def feed_role_image(self, jpeg_bytes: bytes, source_ts: int, *, source: dict[str, Any]) -> None:
        if self._closed or not self._camera_enabled or not jpeg_bytes:
            return
        self.feed_jpeg_frame(jpeg_bytes, source_ts)
        if self._latest_image_event is not None:
            self._role_sources["input.image"] = dict(source)
            self._latest_image_event = replace(self._latest_image_event,
                metadata={**self._latest_image_event.metadata, **source})

    supports_audio_timing = True

    async def submit_audio_frame(
        self,
        audio: bytes,
        *,
        sample_rate: int | None = None,
        source_ts: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._closed or not self._microphone_enabled or not audio:
            return
        payload = audio if isinstance(audio, bytes) else bytes(audio)
        self._latest_audio_level = _pcm_level(payload)
        self._audio_chunks_received += 1
        self._last_media_at_ms = int(source_ts or _now_ms())
        if self._drop_oldest_audio_on_full:
            if self._pending_audio_count() >= self._max_audio_queue_size:
                if not self._drop_oldest_audio():
                    self._audio_packets_dropped += 1
                    return
        else:
            await self._audio_slots.acquire()
        if self._closed:
            self._audio_slots.release()
            return
        event = self._event(
            "audio",
            {
                "encoding": "pcm_s16le",
                "sample_rate": int(sample_rate or self._audio_sample_rate),
                "channels": 1,
                "data": payload,
            },
            source_ts,
        )
        event = replace(event, metadata={"received_monotonic": time.monotonic(), **(metadata or {})})
        if metadata and metadata.get("role"):
            self._role_sources[str(metadata["role"])] = dict(metadata)
        if self._drop_oldest_audio_on_full:
            total_ms = len(payload) * 1000 / (max(1, int(sample_rate or self._audio_sample_rate)) * 2)
            for queued in reversed(tuple(self._pending)):
                if queued.type != "audio":
                    continue
                total_ms += len(queued.payload["data"]) * 1000 / (max(1, queued.payload["sample_rate"]) * 2)
                if total_ms > 500 or (time.monotonic() - queued.metadata.get("received_monotonic", time.monotonic())) * 1000 > 500:
                    self._pending.remove(queued)
                    self._audio_packets_dropped += 1
        self._pending.append(event)
        self._ready.set()

    def submit_text(self, text: str, *, source_ts: int | None = None) -> None:
        """Submit a device text interaction through the perception pipeline."""

        value = str(text or "").strip()
        if self._closed or not value:
            return
        self._submit(
            "text",
            {"text": value, "final": True, "source": "adapter"},
            source_ts,
        )

    def submit_role_text(self, text: str, *, source_ts=None, source: dict[str, Any]) -> None:
        if self._closed or not str(text or "").strip():
            return
        self.submit_text(text, source_ts=source_ts)
        self._role_sources["input.text"] = dict(source)
        if self._pending and self._pending[-1].type == "text":
            self._pending[-1] = replace(self._pending[-1], metadata={**self._pending[-1].metadata, **source})

    def submit_interactions(
        self,
        interactions: Any,
        *,
        source_ts: int | None = None,
    ) -> None:
        if not isinstance(interactions, list):
            return
        for item in interactions:
            if not isinstance(item, dict):
                continue
            if (
                str(item.get("gesture") or "")
                in self._ignored_interaction_gestures
            ):
                continue
            self.submit_text(
                str(item.get("text") or ""),
                source_ts=int(item.get("ts") or source_ts or _now_ms()),
            )

    def submit_microphone_status(
        self,
        state: str,
        *,
        source_ts: int | None = None,
    ) -> None:
        value = str(state or "").strip().lower()
        if self._closed or value not in {"active", "muted", "stopped", "error"}:
            return
        self._submit(
            "control",
            {"kind": "microphone_status", "state": value},
            source_ts,
        )

    def submit_body_state(
        self,
        state: str | dict[str, Any],
        *,
        source_ts: int | None = None,
        device_id: str = "",
    ) -> None:
        """Cache the latest protocol ``body_state`` for subsequent events.

        A dict is one full adapter snapshot, assembled into the model-facing
        text and kept raw for diagnostics. An empty snapshot means "no new
        state" and keeps the previous value, same as an empty string.

        Battery-only packets omit ``uwb`` and must not erase the last structured
        UWB sample used by the reply-turn gate.
        """
        if self._closed:
            return
        received_at_ms = _now_ms()
        if isinstance(state, dict):
            value = _assemble_body_state(state)
            if not value:
                return
            self._body_state_raw = state
            uwb = state.get("uwb")
            if isinstance(uwb, dict):
                self._uwb_raw = dict(uwb)
                self._uwb_received_at_ms = received_at_ms
            # Rising-edge only: body-state snapshots repeat while the fault
            # persists, and each edge must fire exactly one stop fast path.
            stuck = _is_nav_stuck(state)
            if stuck and device_id not in self._nav_stuck_devices:
                self._submit(
                    "control",
                    {
                        "kind": "body_anomaly",
                        "reason": "nav_stuck",
                        "text": NAVIGATION_STUCK_MESSAGE,
                        "ack_text": "导航卡住了，已停止",
                    },
                    source_ts,
                )
            if stuck:
                self._nav_stuck_devices.add(device_id)
            else:
                self._nav_stuck_devices.discard(device_id)
        else:
            value = str(state or "").strip()
            if not value:
                return
            self._body_state_raw = None
        self._device_body_states[device_id] = value
        self._device_state_raw[device_id] = state
        self._body_state = "; ".join(f"{key}: {text}" if key else text
                                     for key, text in self._device_body_states.items())
        self._last_media_at_ms = int(source_ts or received_at_ms)

    def submit_execution_state(
        self, state: dict[str, Any] | str, *, device_id: str,
        connection_id: str, source_ts_ms: int = 0,
    ) -> None:
        """Only backend-identified device media may supply stop recovery evidence."""
        if self._closed or not device_id or not connection_id or not isinstance(state, dict):
            return
        code = state.get("code_status")
        if not isinstance(code, dict):
            return
        generation = f"{self._capture_generation}:{connection_id}"
        previous = self._execution_states.get(device_id)
        if (previous is not None and previous["generation"] == generation
                and source_ts_ms > 0 and source_ts_ms <= previous["source_ts"]):
            return
        self._execution_state = {
            "code_status": dict(code), "received_monotonic": time.monotonic(),
            "source_ts": source_ts_ms, "generation": generation, "device_id": device_id,
        }
        self._execution_states[device_id] = self._execution_state

    def execution_state_for(self, device_id: str) -> dict[str, Any] | None:
        return self._execution_states.get(device_id)

    def forget_device(self, device_id: str) -> None:
        self._device_body_states.pop(device_id, None)
        self._device_state_raw.pop(device_id, None)
        self._nav_stuck_devices.discard(device_id)
        self._body_state = "; ".join(f"{key}: {text}" if key else text
                                     for key, text in self._device_body_states.items())

    def submit_navigation_state(self, state: dict[str, Any] | str, *, device_id: str = "", source_ts_ms: int = 0) -> None:
        """Backend supplies identity from its registered device connection, not payload claims."""
        cfg = self._location.config
        if not cfg.test_mode and not device_id:
            return
        self._location.offer(state, source_ts_ms=source_ts_ms)

    def set_location_buffer(self, buffer: NavigationContextBuffer) -> None:
        """Backend/replay composition hook; never exposed in browser media payloads."""
        self._location = buffer

    def set_speaker_playing(
        self,
        playing: bool,
        *,
        playback_id: str = "",
    ) -> None:
        """Adapter echoes agent audio playback start/stop for busy arbitration."""
        playback_id = str(playback_id or "")
        if playing:
            self._speaker_playing = True
            self._speaker_playback_id = playback_id
            return
        if (
            playback_id
            and self._speaker_playback_id
            and playback_id != self._speaker_playback_id
        ):
            return
        self._speaker_playing = False
        self._speaker_playback_id = ""

    # ------------------------------------------------------------------
    def set_enabled(self, *, camera: bool, microphone: bool) -> None:
        self._camera_enabled = bool(camera)
        self._microphone_enabled = bool(microphone)
        if not camera:
            self._latest_jpeg = None
        if not microphone:
            self._latest_audio_level = 0.0

    def set_state_provider(self, provider: Callable[[], str | None] | None) -> None:
        self._state_provider = provider

    async def barrier(self) -> None:
        if self._closed:
            raise RuntimeError("capture port is closed")
        # Freeze the latest image ahead of the marker: ordinary controls have
        # FIFO priority and would otherwise overtake the last unsent image.
        if self._latest_image_event is not None:
            self._pending.append(self._latest_image_event)
            self._latest_image_event = None
        event = self._event("control", {"kind": "processing_barrier"}, None)
        future = asyncio.get_running_loop().create_future()
        self._barriers[event.sequence] = future
        self._pending.append(event)
        self._ready.set()
        try:
            await future
        finally:
            self._barriers.pop(event.sequence, None)

    def _ack_barrier(self, event: CaptureEvent) -> None:
        future = self._barriers.get(event.sequence)
        if future is not None and not future.done():
            future.set_result(None)

    # CapturePort surface (drained by PerceptionPlane)
    # ------------------------------------------------------------------
    async def events(self) -> AsyncIterator[CaptureEvent]:
        while True:
            event = self._next_event()
            if event is not None:
                try:
                    yield event
                finally:
                    self._ack_barrier(event)
                continue
            if self._closed:
                return
            self._ready.clear()
            # Recheck after clear so an event submitted between the first
            # check and clear cannot be missed.
            event = self._next_event()
            if event is not None:
                try:
                    yield event
                finally:
                    self._ack_barrier(event)
                continue
            await self._ready.wait()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for future in self._barriers.values():
            if not future.done():
                future.set_exception(RuntimeError("capture closed before processing barrier"))
        self._barriers.clear()
        self._pending.clear()
        self._latest_image_event = None
        self._ready.set()

    def reopen(self) -> None:
        """Allow a reused capture port to accept media after pipeline restart."""
        self._capture_generation = uuid4().hex
        self._role_sources.clear()
        self._execution_state = None
        self._execution_states.clear()
        self._device_body_states.clear()
        self._device_state_raw.clear()
        self._nav_stuck_devices.clear()
        self._body_state = ""
        self._body_state_raw = None
        self._uwb_raw = None
        self._speaker_playing = False
        self._speaker_playback_id = ""
        self._closed = False
        self._pending.clear()
        self._latest_image_event = None
        self._latest_jpeg = None
        self._latest_jpeg_source_ts = None
        self._audio_slots = asyncio.Semaphore(self._max_audio_queue_size)
        self._audio_packets_dropped = 0
        self._ready = asyncio.Event()

    def snapshot(self) -> dict[str, Any]:
        return {
            "kind": "device",
            "input_roles": {role: dict(source) for role, source in self._role_sources.items()},
            "bindings": self._binding_state,
            "camera_enabled": self._camera_enabled,
            "microphone_enabled": self._microphone_enabled,
            "source_id": self._session_id,
            "transport": "adapter_ws",
            "has_jpeg": self._latest_jpeg is not None,
            "audio_level": self._latest_audio_level,
            "speaker_playing": self._speaker_playing,
            "frames_received": self._frames_received,
            "audio_chunks_received": self._audio_chunks_received,
            "audio_packets_dropped": self._audio_packets_dropped,
            "audio_queue_limit": self._max_audio_queue_size,
            "audio_overflow_policy": (
                "drop_oldest" if self._drop_oldest_audio_on_full else "block"
            ),
            "last_media_at_ms": self._last_media_at_ms,
            "body_state": self._body_state,
            "body_state_raw": self._body_state_raw,
            "device_states": dict(self._device_state_raw),
            "latest_uwb": self.latest_uwb(),
            "queue_size": (
                len(self._pending)
                + int(self._latest_image_event is not None)
            ),
        }

    # ------------------------------------------------------------------
    def _submit(self, kind: str, payload: Any, source_ts: int | None) -> None:
        event = self._event(kind, payload, source_ts)
        if kind == "image":
            # Images are latest-value state; replacing an unsent frame is the
            # intended rate-control behavior.
            self._latest_image_event = event
        else:
            self._pending.append(event)
        self._ready.set()

    def _event(self, kind: str, payload: Any, source_ts: int | None) -> CaptureEvent:
        self._sequence += 1
        return CaptureEvent(
            sdk_id=self._source_kind,
            session_id=self._session_id,
            sequence=self._sequence,
            timestamp_ms=int(source_ts or _now_ms()),
            type=kind,  # type: ignore[arg-type]
            payload=payload,
            state=self.body_state(),
            metadata={
                "capture_source_id": f"{self._source_kind}:{self._session_id}",
                "capture_id": f"{self._source_kind}:{self._session_id}:{self._sequence}:{int(source_ts or 0)}",
                "location_context": self._location.snapshot(int(source_ts or 0)),
            } if kind == "image" else {},
        )

    def _next_event(self) -> CaptureEvent | None:
        if self._pending:
            event = self._pending.popleft()
            if event.type == "audio" and not self._drop_oldest_audio_on_full:
                self._audio_slots.release()
            return event
        event, self._latest_image_event = self._latest_image_event, None
        return event

    def _drop_oldest_audio(self) -> bool:
        for index, event in enumerate(self._pending):
            if event.type == "audio":
                del self._pending[index]
                self._audio_packets_dropped += 1
                return True
        return False

    def _pending_audio_count(self) -> int:
        return sum(event.type == "audio" for event in self._pending)


_KNOWN_BODY_STATE_SECTIONS = {
    "device_status",
    "uwb",
    "code_status",
    "code_result",
    "summary",
}
# Adapter's placeholder for "no result yet" — same silence as an empty error.
_CODE_RESULT_EMPTY_ERRORS = {"", "No execution result available"}


def _is_nav_stuck(payload: dict[str, Any]) -> bool:
    """Navigation-stuck signature in one adapter body-state snapshot.

    Both conditions are structural: a failed structured code result whose
    stdout carries the slam_nav stuck marker. Anything missing or reshaped
    is not a stuck signal.
    """
    code_result = payload.get("code_result")
    if not isinstance(code_result, dict):
        return False
    result = code_result.get("result")
    if not isinstance(result, dict) or str(result.get("status") or "") != "failed":
        return False
    return "[slam_nav] FAIL stuck" in str(result.get("stdout") or "")


def _assemble_body_state(payload: dict[str, Any]) -> str:
    """Render one adapter body-state snapshot as the model-facing text."""
    summary = str(payload.get("summary") or "").strip()
    if summary:
        return summary
    parts: list[str] = []
    device = payload.get("device_status")
    if isinstance(device, dict):
        parts.extend(_render_device_status(device))
    uwb = payload.get("uwb")
    if isinstance(uwb, dict):
        parts.append(_render_uwb(uwb))
    code_status = payload.get("code_status")
    if isinstance(code_status, dict):
        part = _render_code_status(code_status)
        if part:
            parts.append(part)
    code_result = payload.get("code_result")
    if isinstance(code_result, dict):
        part = _render_code_result(code_result)
        if part:
            parts.append(part)
    unknown = {
        key: value
        for key, value in payload.items()
        if key not in _KNOWN_BODY_STATE_SECTIONS
    }
    if unknown:
        parts.append(
            "其他: " + json.dumps(unknown, ensure_ascii=False, separators=(",", ":"))
        )
    return "; ".join(parts)


def _render_device_status(device: dict[str, Any]) -> list[str]:
    battery = device.get("battery_percent")
    max_c = device.get("motor_temp_max_c")
    avg_c = device.get("motor_temp_avg_c")
    warn = _positive_count(device.get("motor_temp_warn_count"))
    hot = _positive_count(device.get("motor_temp_hot_count"))
    parts: list[str] = []
    if _is_number(battery):
        parts.append(f"电量 {_trunc(battery, 0)}%")
    if _is_number(max_c) or _is_number(avg_c) or warn or hot:
        bits = []
        if _is_number(max_c):
            bits.append(f"最高 {_trunc(max_c, 1)}°C")
        if _is_number(avg_c):
            bits.append(f"平均 {_trunc(avg_c, 1)}°C")
        notes = []
        if warn:
            notes.append(f"温度告警 {warn} 次")
        if hot:
            notes.append(f"过热 {hot} 次")
        text = "电机温度 " + " / ".join(bits) if bits else "电机温度"
        if notes:
            text += f" ({'、'.join(notes)})"
        parts.append(text)
    return parts


def _render_uwb(uwb: dict[str, Any]) -> str:
    if uwb.get("available") is not True:
        return "UWB 无信号"
    distance = uwb.get("distance_m")
    angle = uwb.get("raw_angle_deg")
    quality = uwb.get("quality")
    bits = []
    if _is_number(distance):
        bits.append(f"{_trunc(distance, 2)}m")
    if _is_number(angle):
        # Adapter contract: negative angle is to the robot's left, positive right.
        direction = "正前方" if angle == 0 else ("左侧" if angle < 0 else "右侧")
        bits.append(f"{direction} {_trunc(abs(angle), 1)}°")
    text = "UWB 目标 " + ", ".join(bits) if bits else "UWB 目标"
    if _is_number(quality):
        text += f" (信号质量 {_trunc(quality, 0)})"
    return text


def _render_code_status(status: dict[str, Any]) -> str:
    """Run-state summary; idle stays silent so "not mentioned" means "no run".

    The status enum is adapter-defined, so non-idle values are echoed as-is.
    """
    if status.get("is_running") is True:
        duration = status.get("duration")
        if _is_number(duration) and duration > 0:
            return f"代码执行中 (已 {_trunc(duration, 1)}秒)"
        return "代码执行中"
    state = str(status.get("status") or "").strip()
    if not state or state == "idle":
        return ""
    text = f"代码执行: {state}"
    stop_reason = str(status.get("stop_reason") or "").strip()
    if stop_reason:
        text += f" ({stop_reason})"
    duration = status.get("duration")
    if _is_number(duration) and duration > 0:
        text += f" 历时 {_trunc(duration, 1)}秒"
    return text


def _render_code_result(result: dict[str, Any]) -> str:
    """Latest execution outcome; empty placeholders stay silent.

    Only a plain-string result is inlined (truncated). Structured results
    are execution bookkeeping (status/execution_id/exit_code/…) the model
    doesn't need here — the full data already reaches it through the
    tool_result round-trip.
    """
    value = result.get("result")
    success = result.get("success") is True
    error = str(result.get("error") or "").strip()
    if value is None and not success and error in _CODE_RESULT_EMPTY_ERRORS:
        return ""
    if success:
        text = "上次代码结果: 成功"
    else:
        text = "上次代码结果: 失败"
        if error:
            text += f" ({error})"
    if isinstance(value, str):
        snippet = value.strip()
        if snippet:
            snippet = snippet[:60] + "…" if len(snippet) > 60 else snippet
            text += f" → {snippet}"
    return text


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_count(value: Any) -> int:
    return int(value) if _is_number(value) and value > 0 else 0


def _trunc(value: float, decimals: int) -> str:
    """Fixed-width decimal without rounding: pad zeros, drop extra digits.

    Decimal(str(value)) avoids float artifacts such as 47.4 * 10 == 473.99…
    that would make naive int truncation lose a digit.
    """
    quantum = Decimal(1).scaleb(-decimals)
    truncated = Decimal(str(value)).quantize(quantum, rounding=ROUND_DOWN)
    return f"{truncated:f}"


def _camera_source_ts(value: Any) -> int | None:
    """Adapter/camera timestamp only. 0/None/invalid means unknown."""
    try:
        timestamp = int(value)
    except (TypeError, ValueError):
        return None
    return timestamp if timestamp > 0 else None


def _now_ms() -> int:
    return int(time.time() * 1000)


def _pcm_level(payload: bytes) -> float:
    if len(payload) < 2:
        return 0.0
    try:
        import numpy as np

        usable = payload[: len(payload) - (len(payload) % 2)]
        samples = np.frombuffer(usable, dtype=np.int16)
        return float(np.abs(samples).mean() / 32767.0) if samples.size else 0.0
    except Exception:
        return 0.0
