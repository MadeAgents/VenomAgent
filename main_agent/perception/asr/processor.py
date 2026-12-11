# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from config import load_runtime_config

from main_agent.perception.asr.audio_buffer import UtteranceAudioBuffer
from main_agent.perception.asr.contracts import AsrDeliveryReceipt, AsrSignal
from main_agent.perception.asr.preprocessor import RealtimeAudioPreprocessor
from main_agent.perception.asr.voice_activity import SpeechActivity
from main_agent.perception.config import AsrConfig, load_perception_config, resolve_asr_provider
from providers.audio._helpers import is_connection_closed_error
from providers.audio.doubao_asr import DoubaoAsrSession, DoubaoConnection
from providers.audio.qwen_asr import QwenAsrSession
from utils.observer import NoOpTraceObserver, TraceObserver, emit_event

logger = logging.getLogger(__name__)

_TICK_SEC = 0.5
_EVENT_TS_FALLBACK_MS = 300
_ASR_DRAIN_TIMEOUT_SEC = 2.0
_ASR_DRAIN_IDLE_SEC = 0.2
_LOCAL_ASR_QUEUE_LIMIT = 32
_REMOTE_ASR_QUEUE_LIMIT = 512
_PROVIDER_EVENT_QUEUE_LIMIT = 512
_AUDIO_LOG_INTERVAL_SEC = 2.0
_AUDIO_LOG_PACKET_INTERVAL = 20
_AUDIO_QUEUE_BUDGET_MS = 500
_WATCHDOG_TICK_SEC = 0.1

@dataclass(frozen=True)
class _AudioPacket:
    session_id: str
    timestamp_ms: int
    data: memoryview
    sample_rate: int
    queued_at: float = field(default_factory=time.monotonic)
    queued_timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    generation: int = 0
    received_at: float = 0.0
    capture_age_ms: float = 0.0


@dataclass(frozen=True)
class _FinalizePacket:
    session_id: str
    reason: str
    boundary_id: int
    queued_at: float
    queued_timestamp_ms: int


@dataclass(frozen=True)
class _PendingFinalize:
    session_id: str
    reason: str
    boundary_id: int
    start_ts: int
    end_ts: int
    stream_end_offset_ms: int
    requested_at: float
    requested_timestamp_ms: int


_AsrQueuePacket = _AudioPacket | _FinalizePacket | None


class _RealtimeAsrQueue:
    """Bounded local ASR input queue that never blocks audio producers.

    Audio is the only high-rate packet type, so capacity is counted in audio
    packets. Finalize and close packets are retained even when that limit is
    reached; this preserves utterance-boundary ordering during overload.
    """

    def __init__(
        self,
        *,
        audio_limit: int,
        observer: TraceObserver,
    ) -> None:
        self._audio_limit = max(1, int(audio_limit))
        self._observer = observer
        self._items: deque[_AsrQueuePacket] = deque()
        self._ready = asyncio.Event()
        self._audio_count = 0
        self._audio_packets_dropped = 0
        self._overflow_events_emitted = 0
        self._audio_duration_ms = 0

    async def put(self, item: _AsrQueuePacket) -> None:
        self.put_nowait(item)

    def put_nowait(self, item: _AsrQueuePacket) -> None:
        if isinstance(item, _AudioPacket):
            duration = _pcm_duration_ms(item.data, item.sample_rate)
            if duration > _AUDIO_QUEUE_BUDGET_MS:
                size = item.sample_rate * 2 * _AUDIO_QUEUE_BUDGET_MS // 1000
                item = replace(item, data=item.data[-size:])
                duration = _AUDIO_QUEUE_BUDGET_MS
            while self._audio_count and (
                self._audio_count >= self._audio_limit
                or self._audio_duration_ms + duration > _AUDIO_QUEUE_BUDGET_MS
            ):
                self._drop_oldest_audio()
                self._audio_packets_dropped += 1
                self._emit_overflow()
            self._audio_duration_ms += duration
        self._items.append(item)
        if isinstance(item, _AudioPacket):
            self._audio_count += 1
        self._ready.set()

    async def get(self) -> _AsrQueuePacket:
        while not self._items:
            self._ready.clear()
            if self._items:
                self._ready.set()
                continue
            await self._ready.wait()
        return self.get_nowait()

    def get_nowait(self) -> _AsrQueuePacket:
        if not self._items:
            raise asyncio.QueueEmpty
        item = self._items.popleft()
        if isinstance(item, _AudioPacket):
            self._audio_count -= 1
            self._audio_duration_ms -= _pcm_duration_ms(item.data, item.sample_rate)
        return item

    def empty(self) -> bool:
        return not self._items

    def qsize(self) -> int:
        return len(self._items)

    @property
    def audio_size(self) -> int:
        return self._audio_count

    @property
    def audio_limit(self) -> int:
        return self._audio_limit

    @property
    def audio_packets_dropped(self) -> int:
        return self._audio_packets_dropped

    def _drop_oldest_audio(self) -> None:
        for index, item in enumerate(self._items):
            if isinstance(item, _AudioPacket):
                del self._items[index]
                self._audio_count -= 1
                self._audio_duration_ms -= _pcm_duration_ms(item.data, item.sample_rate)
                return

    def discard_audio(self) -> None:
        while self._audio_count:
            self._drop_oldest_audio()
            self._audio_packets_dropped += 1

    def _emit_overflow(self) -> None:
        self._overflow_events_emitted += 1
        if self._overflow_events_emitted > 1 and self._overflow_events_emitted % 16:
            return
        emit_event(
            "perception",
            "asr_audio_queue_overflow",
            {
                "audio_packets_dropped": self._audio_packets_dropped,
                "audio_queue_limit": self._audio_limit,
                "queued_audio": self._audio_count,
            },
            observer=self._observer,
        )


class _BoundedProviderEventQueue(asyncio.Queue[dict[str, Any]]):
    """Bounded provider-event queue that drops the oldest event when full.

    Providers push from SDK callback threads via ``put_nowait``; a plain
    bounded queue would raise QueueFull inside the event loop instead.
    """

    def __init__(self, *, maxsize: int, observer: TraceObserver) -> None:
        super().__init__(maxsize=max(1, int(maxsize)))
        self._observer = observer
        self._dropped = 0

    @property
    def dropped(self) -> int:
        return self._dropped

    def offer_doubao(self, event: dict[str, Any]) -> bool:
        """Coalesce previews; preserve space and ordering for terminal events."""
        kind = event["doubao_kind"]
        for pending in tuple(self._queue):
            if pending.get("doubao_kind") != "partial":
                continue
            same_utterance = (
                pending["generation"] == event["generation"]
                and pending["args"][0] == event["args"][0]
            )
            if same_utterance and kind == "partial":
                pending.update(event)
                return True
            if (same_utterance and kind == "utterance") or self.full():
                self._queue.remove(pending)
                self.task_done()
        if self.full():
            return kind == "partial"  # Previews are best effort under overload.
        super().put_nowait(event)
        return True

    def put_nowait(self, item: dict[str, Any]) -> None:
        if self.full():
            try:
                super().get_nowait()
            except asyncio.QueueEmpty:
                pass
            self._dropped += 1
            if self._dropped == 1 or self._dropped % 16 == 0:
                emit_event(
                    "perception",
                    "asr_provider_event_queue_overflow",
                    {"provider_events_dropped": self._dropped},
                    observer=self._observer,
                )
        super().put_nowait(item)


class _AsrSignalQueue(asyncio.Queue[AsrSignal]):
    def offer(self, signal: AsrSignal) -> bool:
        for pending in tuple(self._queue):
            if pending.kind != "speech_partial":
                continue
            same_utterance = (
                pending.metadata.get("asr_generation") == signal.metadata.get("asr_generation")
                and pending.session_id == signal.session_id
                and pending.start_timestamp_ms == signal.start_timestamp_ms
            )
            if same_utterance and signal.kind == "speech_partial":
                # Keep its position before the final, but display the latest text.
                self._queue[self._queue.index(pending)] = signal
                return True
            if (same_utterance and signal.kind in {"speech_final", "speech_aborted"}) or self.full():
                self._queue.remove(pending)
                self.task_done()
        if self.full():
            return signal.kind == "speech_partial"
        self.put_nowait(signal)
        return True


class AsrProcessor:
    """ASR stream processor with bounded live PCM and audio fallback.

    Capture producers submit PCM to one internal FIFO. Final transcripts are
    paired with an :class:`AudioBufferRef`; no contiguous utterance copy is
    created for the Brain protocol.
    """

    def __init__(
        self,
        *,
        on_signal: Callable[[AsrSignal], Awaitable[AsrDeliveryReceipt | None]],
        on_health_changed: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        observer: TraceObserver | None = None,
        config: AsrConfig | None = None,
        enabled: bool | None = None,
        model: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
        language: str | None = None,
        sample_rate: int | None = None,
        vad_threshold: float | None = None,
        silence_duration_ms: int | None = None,
        retention_ms: int | None = None,
        result_timeout_sec: float | None = None,
        conversation_factory: Callable[[Any], Any] | None = None,
        doubao_connection_factory: Callable[[], DoubaoConnection] | None = None,
    ) -> None:
        config = config or load_perception_config().asr
        self._on_signal = on_signal
        self._on_health_changed = on_health_changed
        self._observer = observer or NoOpTraceObserver()
        self._enabled = config.enabled if enabled is None else bool(enabled)
        # Text-confirmed interruption requires previews, including final-only deployments.
        self._partial_enabled = config.partial_enabled or load_runtime_config().interrupt_on_speech_start
        self._sample_rate = max(1, int(sample_rate or config.sample_rate))
        self._vad_threshold = _normalized_threshold(
            config.vad_threshold if vad_threshold is None else vad_threshold
        )
        self._asr_mode = resolve_asr_provider(config.provider)
        self._use_doubao = self._asr_mode == "doubao-realtime"
        self._provider_name = "doubao" if self._use_doubao else "qwen"
        self._silence_duration_ms = int(
            config.silence_duration_ms
            if silence_duration_ms is None
            else silence_duration_ms
        )
        self._silence_timeout_sec = self._silence_duration_ms / 1000.0
        self._pending_timeout_sec = config.pending_timeout_sec
        self._active_timeout_sec = config.active_timeout_sec
        self._max_utterance_sec = config.max_utterance_ms / 1000.0
        self._session_rotate_sec = config.session_rotate_sec
        self._delivery_failure_threshold = config.delivery_failure_threshold
        self._connected_at = time.monotonic()
        self._rotate_pending = False
        self._pending_terminals: dict[str, tuple[AsrSignal, float]] = {}
        self._delivery_fault_keys: deque[str] = deque(maxlen=32)
        self._delivery_failures = 0
        self._delivery_outage_id = ""
        self._delivery_announced = False
        self._finalize_timeout_sec = config.finalize_timeout_ms / 1000.0
        self._result_timeout_sec = max(
            0.1,
            float(
                result_timeout_sec
                if result_timeout_sec is not None
                else config.result_timeout_ms / 1000.0
            ),
        )
        self._io_timeout_sec = config.io_timeout_sec
        self._keepalive_interval_sec = config.keepalive_interval_sec
        self._max_reconnect_attempts = config.max_reconnect_attempts
        self._model = model or config.qwen.model
        self._url = url or config.qwen.url
        self._api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        self._language = language or config.qwen.language
        self._doubao = config.doubao
        self._conversation_factory = conversation_factory
        self._doubao_connection_factory = doubao_connection_factory

        # Both transports drop the oldest audio packet under overload: a
        # blocking remote queue pegs end-to-end latency at queue depth
        # (512 x 160ms ~= 82s) whenever the cloud ASR session lags.
        if _env_flag("VENOM_LOCAL_IPC_ENABLED"):
            self._audio_queue_limit = _bounded_int(
                os.environ.get("VENOM_LOCAL_ASR_AUDIO_QUEUE_SIZE"),
                default=_LOCAL_ASR_QUEUE_LIMIT,
                minimum=1,
                maximum=_REMOTE_ASR_QUEUE_LIMIT,
            )
        else:
            self._audio_queue_limit = _bounded_int(
                os.environ.get("VENOM_REMOTE_ASR_AUDIO_QUEUE_SIZE"),
                default=_REMOTE_ASR_QUEUE_LIMIT,
                minimum=1,
                maximum=_REMOTE_ASR_QUEUE_LIMIT,
            )
        self._audio_queue: _RealtimeAsrQueue = _RealtimeAsrQueue(
            audio_limit=self._audio_queue_limit,
            observer=self._observer,
        )
        self._audio_overflow_policy = "drop_oldest"
        self._provider_events: _BoundedProviderEventQueue = (
            _BoundedProviderEventQueue(
                maxsize=_PROVIDER_EVENT_QUEUE_LIMIT,
                observer=self._observer,
            )
        )
        self._buffer = UtteranceAudioBuffer(
            retention_ms=int(retention_ms or config.retention_ms)
        )
        preprocess = config.preprocess
        self._preprocessor = RealtimeAudioPreprocessor(
            sample_rate=self._sample_rate,
            enabled=preprocess.enabled,
            highpass_hz=preprocess.highpass_hz,
            rms_gate=preprocess.rms_gate,
            peak_gate_multiplier=preprocess.peak_gate_multiplier,
            vad_enabled=preprocess.local_vad_enabled,
            vad_mode=preprocess.local_vad_mode,
            vad_min_ratio=preprocess.local_vad_min_ratio,
            vad_rms_gate_multiplier=preprocess.local_vad_rms_multiplier,
        )
        self._session: Any | None = None
        self._active_start_ts: int | None = None
        self._active_started_at: float | None = None
        self._pending_windows: deque[tuple[int, int, float]] = deque()
        self._forced_window: tuple[int, int] | None = None
        self._forced_window_queued_at: float | None = None
        self._pending_finalize: _PendingFinalize | None = None
        self._next_boundary_id = 0
        self._doubao_active_start_offset: int | None = None
        self._closed_doubao_start_offsets: deque[int] = deque(maxlen=32)
        self._closed_doubao_until_offset = 0
        self._last_closed_audio_ts = 0
        self._latest_audio_ts = 0
        self._latest_session_id = "default"
        self._closed = False
        self._closing = False
        self._stopping = False
        self._wake = asyncio.Event()
        # Diagnostics are deliberately low-cardinality so a long-running
        # microphone session does not flood the service log.
        self._audio_packets = 0
        self._audio_bytes = 0
        self._audio_zeroed_packets = 0
        self._last_audio_log_at = 0.0
        self._last_audio_log_packet = 0
        self._last_pipeline_log_at = 0.0
        self._pipeline_maxima: dict[str, float] = {}
        self._pipeline_packets = 0
        self._signal_queue = _AsrSignalQueue(maxsize=128)
        self._signal_task: asyncio.Task[Any] | None = None
        self._signal_timeout_sec = min(1.0, self._io_timeout_sec)
        self._finalize_deadlines: dict[int, _FinalizePacket] = {}
        self._last_capture_audio_ts = 0
        self._capture_epoch: tuple[str, int] | None = None
        self._drop_audio_before_ts = 0
        self._awaiting_result_since: float | None = None
        self._speech_activity = SpeechActivity(
            sample_rate=self._sample_rate, mode=config.health_vad_mode,
            min_voiced_ms=config.health_min_voiced_ms,
            silence_ms=self._silence_duration_ms,
        ) if self._use_doubao else None
        self._health_speech_start_ts: int | None = None
        self._presentation_start_ts: int | None = None

        logger.info(
            "ASR processor initialized provider=%s mode=%s enabled=%s "
            "sample_rate=%s vad_threshold=%.3f preprocess=%s local_vad=%s",
            self._provider_name,
            self._asr_mode,
            self._enabled,
            self._sample_rate,
            self._vad_threshold,
            bool(preprocess.enabled),
            bool(preprocess.local_vad_enabled),
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def generation(self) -> int:
        return int(getattr(self._session, "generation", 0))

    @property
    def vad_threshold(self) -> float:
        return self._vad_threshold

    def set_vad_threshold(self, threshold: float) -> None:
        self._vad_threshold = _normalized_threshold(threshold)
        if self._session is not None and not self._use_doubao:
            self._session.update_vad_threshold(self._vad_threshold)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self._wake.set()

    async def abort_active(self, reason: str, *, session_id: str = "") -> bool:
        """Terminate an open utterance through the normal lifecycle channel."""
        if self._active_start_ts is None:
            return False
        if session_id:
            self._latest_session_id = session_id
        await self._abort_active(reason)
        return True

    async def finalize_active(
        self,
        reason: str,
        *,
        session_id: str = "",
    ) -> bool:
        """Queue an utterance boundary behind retained PCM with a bounded deadline."""
        if not self._enabled or self._closed or self._closing:
            return False
        self._next_boundary_id += 1
        queued_at = time.monotonic()
        packet = _FinalizePacket(
            session_id=session_id or self._latest_session_id,
            reason=str(reason or "input_finalized"),
            boundary_id=self._next_boundary_id,
            queued_at=queued_at,
            queued_timestamp_ms=int(time.time() * 1000),
        )
        self._finalize_deadlines[packet.boundary_id] = packet
        await self._audio_queue.put(packet)
        logger.info(
            "ASR finalize queued provider=%s session=%s boundary_id=%s reason=%s "
            "queue_depth=%s queued_timestamp_ms=%s",
            self._provider_name,
            session_id or self._latest_session_id,
            self._next_boundary_id,
            reason,
            self._audio_queue.qsize(),
            int(time.time() * 1000),
        )
        return True

    async def submit(
        self,
        *,
        session_id: str,
        timestamp_ms: int,
        data: bytes | bytearray | memoryview,
        sample_rate: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        metadata = metadata or {}
        received_at = float(metadata.get("received_monotonic") or time.monotonic())
        capture_age_ms = max(0.0, float(metadata.get("capture_age_ms") or 0))
        if (time.monotonic() - received_at) * 1000 + capture_age_ms > _AUDIO_QUEUE_BUDGET_MS:
            self._audio_queue._audio_packets_dropped += 1
            return
        view, normalized_rate = normalize_pcm(data, source_rate=sample_rate, target_rate=self._sample_rate)
        if not view:
            return
        if not self._enabled:
            await self._emit_direct_audio(
                session_id=session_id,
                timestamp_ms=timestamp_ms,
                data=view,
                sample_rate=normalized_rate,
                reason="asr_disabled",
            )
            return
        self._last_capture_audio_ts = max(self._last_capture_audio_ts, int(timestamp_ms))
        if self._use_doubao and self._session is not None and not getattr(self._session, "ready", True):
            self._drop_audio_before_ts = self._last_capture_audio_ts
            return
        if timestamp_ms and timestamp_ms <= self._drop_audio_before_ts:
            return
        if metadata.get("capture_epoch") is not None:
            capture_epoch = (session_id, int(metadata["capture_epoch"]))
            if self._capture_epoch is not None and capture_epoch != self._capture_epoch:
                if self._active_start_ts is not None and self._pending_finalize is None and not self._finalize_deadlines:
                    await self.finalize_active("capture_interval_changed", session_id=session_id)
            self._capture_epoch = capture_epoch
        await self._audio_queue.put(_AudioPacket(
            session_id=session_id or "default",
            timestamp_ms=int(timestamp_ms or 0),
            data=view,
            sample_rate=normalized_rate,
            generation=int(getattr(self._session, "generation", 0)),
            received_at=received_at, capture_age_ms=capture_age_ms,
        ))

    async def run(self) -> None:
        while not self._closed:
            if self._closing:
                await self._drain_audio_queue_to_buffer()
                await self._flush_all("asr_closed")
                self._closed = True
                break
            if not self._enabled:
                await self._drain_audio_queue_to_buffer()
                await self._flush_all("asr_disabled")
                self._wake.clear()
                await self._wake.wait()
                continue
            try:
                self._session = self._create_session()
                try:
                    await self._session.connect()
                except Exception:
                    if not self._use_doubao:
                        raise
                    await self._session.reconnect(reason="initial_connect_failed")
                if getattr(self._session, "ready", True):
                    logger.info(
                        "ASR provider connected provider=%s mode=%s queued_audio=%s",
                        self._provider_name,
                        self._asr_mode,
                        self._audio_queue.qsize(),
                    )
                    emit_event(
                        "perception",
                        "realtime_asr_connected",
                        {"provider": self._provider_name, "mode": self._asr_mode},
                        observer=self._observer,
                    )
                await self._run_connected()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception(
                    "ASR session stopped provider=%s audio_packets=%s queued_audio=%s",
                    self._provider_name,
                    self._audio_packets,
                    self._audio_queue.qsize(),
                )
                emit_event(
                    "perception",
                    "realtime_asr_error",
                    {"provider": self._provider_name, "error": str(exc)},
                    observer=self._observer,
                )
                await self._run_disconnected_until_retry()
            finally:
                await self._finish_session()
        await self._flush_all("asr_closed")

    def close(self) -> None:
        if self._closed or self._closing:
            return
        self._closing = True
        self._wake.set()
        try:
            self._audio_queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "provider": self._provider_name,
            "mode": self._asr_mode,
            "vad_threshold": self._vad_threshold,
            "queued_audio": self._audio_queue.qsize(),
            "audio_packets_dropped": self._audio_queue.audio_packets_dropped,
            "audio_queue_limit": self._audio_queue_limit,
            "audio_overflow_policy": self._audio_overflow_policy,
            "provider_events_dropped": self._provider_events.dropped,
            "audio_packets": self._audio_packets,
            "audio_bytes": self._audio_bytes,
            "audio_zeroed_packets": self._audio_zeroed_packets,
        }

    def _create_session(self) -> Any:
        if self._use_doubao:
            return DoubaoAsrSession(
                url=self._doubao.url,
                app_id=os.environ.get("DOUBAO_ASR_APP_ID"),
                access_token=os.environ.get("DOUBAO_ASR_ACCESS_TOKEN"),
                api_key=os.environ.get("DOUBAO_ASR_API_KEY"),
                resource_id=self._doubao.resource_id,
                connect_timeout_sec=self._doubao.connect_timeout_sec,
                io_timeout_sec=self._io_timeout_sec,
                sample_rate=self._sample_rate,
                language=self._doubao.language,
                hotwords=self._doubao.hotwords,
                silence_duration_ms=self._silence_duration_ms,
                max_reconnect_attempts=self._max_reconnect_attempts,
                on_utterance=self._queue_doubao_utterance,
                on_partial=self._queue_doubao_partial if self._partial_enabled else None,
                on_utterance_start=self._queue_doubao_start,
                on_stream_finalized=self._queue_doubao_finalized,
                on_reconnected=self._on_reconnected,
                on_health_changed=self._handle_health_changed,
                observer=self._observer,
                connection_factory=self._doubao_connection_factory,
            )
        return QwenAsrSession(
            model=self._model,
            url=self._url,
            api_key=self._api_key,
            language=self._language,
            sample_rate=self._sample_rate,
            vad_threshold=self._vad_threshold,
            silence_duration_ms=self._silence_duration_ms,
            io_timeout_sec=self._io_timeout_sec,
            keepalive_interval_sec=self._keepalive_interval_sec,
            max_reconnect_attempts=self._max_reconnect_attempts,
            event_queue=self._provider_events,
            observer=self._observer,
            conversation_factory=self._conversation_factory,
        )

    async def _monitor_event_loop(self) -> None:
        """Separate scheduler stalls from time spent awaiting the audio worker."""
        while True:
            due_at = time.monotonic() + 2.0
            await asyncio.sleep(2.0)
            emit_event("perception", "asr_event_loop_lag", {
                "provider": self._provider_name,
                "event_loop_lag_ms": round(max(0, time.monotonic() - due_at) * 1000, 2),
                "queued_audio": self._audio_queue.audio_size,
            }, observer=self._observer)

    async def _run_connected(self) -> None:
        self._signal_task = asyncio.create_task(self._signal_loop(), name="asr-signals")
        tasks = {
            asyncio.create_task(self._audio_sender(), name="asr-send"),
            asyncio.create_task(self._provider_event_loop(), name="asr-results"),
            asyncio.create_task(self._watchdog_loop(), name="asr-watchdog"),
            asyncio.create_task(self._monitor_event_loop(), name="asr-loop-monitor"),
            self._signal_task,
        }
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
            if self._closing:
                self._closed = True
            elif not self._closed and self._enabled:
                raise RuntimeError("ASR worker exited unexpectedly")
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._signal_task = None
            if not self._enabled:
                await self._drain_audio_queue_to_buffer()
                await self._flush_all("asr_disabled")

    async def _audio_sender(self) -> None:
        while not self._closed and self._enabled:
            if self._pending_finalize is not None:
                await asyncio.sleep(_WATCHDOG_TICK_SEC)
                continue
            try:
                packet = await asyncio.wait_for(self._audio_queue.get(), timeout=_TICK_SEC)
            except asyncio.TimeoutError:
                await self._handle_idle()
                continue
            if packet is None:
                self._closed = True
                return
            if isinstance(packet, _FinalizePacket):
                if self._finalize_deadlines.pop(packet.boundary_id, None) is not None:
                    await self._handle_finalize(packet)
                continue
            stale = (time.monotonic() - (packet.received_at or packet.queued_at)) * 1000 + packet.capture_age_ms > _AUDIO_QUEUE_BUDGET_MS
            unavailable = self._use_doubao and not getattr(self._session, "ready", True)
            old_generation = packet.generation != int(getattr(self._session, "generation", 0))
            if stale or unavailable or old_generation:
                self._audio_queue._audio_packets_dropped += 1
                continue
            await self._handle_audio(packet)

    async def _provider_event_loop(self) -> None:
        while True:
            event = await self._provider_events.get()
            await self._handle_queued_provider_event(event)

    async def _handle_queued_provider_event(self, event: dict[str, Any]) -> None:
        if event.get("doubao_kind"):
            if event["generation"] != int(getattr(self._session, "generation", 0)):
                return
            handler = {
                "start": self._on_doubao_start,
                "partial": self._on_doubao_partial,
                "utterance": self._on_doubao_utterance,
                "finalized": self._on_doubao_stream_finalized,
            }[event["doubao_kind"]]
            await handler(*event["args"])
        else:
            await self._handle_provider_event(event)

    async def _watchdog_loop(self) -> None:
        last_log_at = 0.0
        while not self._closed and not self._closing and self._enabled:
            due_at = time.monotonic() + _WATCHDOG_TICK_SEC
            await asyncio.sleep(_WATCHDOG_TICK_SEC)
            now = time.monotonic()
            if now - last_log_at >= 2.0:
                emit_event("perception", "asr_worker_tick", {
                    "provider": self._provider_name,
                    "worker_tick_lag_ms": round(max(0, now - due_at) * 1000, 2),
                    "queued_audio": self._audio_queue.audio_size,
                }, observer=self._observer)
                last_log_at = now
            for boundary_id, packet in tuple(self._finalize_deadlines.items()):
                if now - packet.queued_at > self._finalize_timeout_sec:
                    self._finalize_deadlines.pop(boundary_id, None)
                    await self._abort_finalize_packet(packet, suffix="queue_timeout")
                    await self._request_doubao_reconnect("finalize_queue_timeout")
            await self._expire_state()
            await self._flush_expired()

    async def _queue_doubao_event(self, kind: str, *args: Any) -> None:
        if not self._provider_events.offer_doubao({
            "doubao_kind": kind, "args": args,
            "generation": int(getattr(self._session, "generation", 0)),
        }):
            emit_event("perception", "asr_provider_event_queue_overflow", {
                "provider": "doubao", "reason": "result_consumer_stalled",
            }, observer=self._observer)
            await self._request_doubao_reconnect("result_queue_overflow")

    async def _queue_doubao_start(self, start: int) -> None:
        await self._queue_doubao_event("start", start)

    async def _queue_doubao_utterance(self, start: int, end: int, text: str) -> None:
        await self._queue_doubao_event("utterance", start, end, text, self._doubao_response_timing())

    async def _queue_doubao_partial(self, start: int, end: int, text: str) -> None:
        await self._queue_doubao_event("partial", start, end, text, self._doubao_response_timing())

    def _doubao_response_timing(self) -> dict[str, Any]:
        received_ms, received_at = getattr(self._session, "response_timing", (0, 0.0))
        return {
            "provider_received_timestamp_ms": received_ms or int(time.time() * 1000),
            "provider_received_at": received_at or time.monotonic(),
        }

    async def _queue_doubao_finalized(self, end: int, emitted: bool) -> None:
        await self._queue_doubao_event("finalized", end, emitted)

    @staticmethod
    def _signal_key(signal: AsrSignal) -> str:
        return f"{signal.metadata.get('asr_generation', 0)}:{signal.session_id}:{signal.start_timestamp_ms}"

    async def _emit_signal(self, signal: AsrSignal) -> None:
        if signal.kind == "speech_partial" and not self._partial_enabled:
            return
        signal = replace(signal, metadata={
            **signal.metadata, "asr_generation": self.generation,
        })
        if signal.kind in {"speech_final", "speech_aborted"}:
            if self._active_start_ts is None or self._active_start_ts == signal.start_timestamp_ms:
                # Clear at publication: a delayed receipt for this terminal
                # must not erase the next utterance's watchdog evidence.
                self._reset_result_wait()
            self._pending_terminals[self._signal_key(signal)] = (signal, time.monotonic())
        if self._signal_task is None:
            await self._deliver_signal(signal)
            return
        if not self._signal_queue.offer(signal):
            emit_event("perception", "asr_signal_queue_overflow", {}, observer=self._observer)
            while not self._signal_queue.empty():
                self._signal_queue.get_nowait()
            await self._request_doubao_reconnect("signal_queue_overflow")
            return

    async def _signal_loop(self) -> None:
        while True:
            signal = await self._signal_queue.get()
            if signal.metadata.get("asr_generation") != self.generation:
                self._pending_terminals.pop(self._signal_key(signal), None)
                continue
            await self._deliver_signal(signal)

    async def _deliver_signal(self, signal: AsrSignal) -> None:
        try:
            receipt = await asyncio.wait_for(self._on_signal(signal), timeout=self._signal_timeout_sec)
            await self._accept_delivery_receipt(signal, receipt)
        except Exception as exc:
            emit_event("perception", "asr_signal_delivery_failed", {
                "kind": signal.kind, "error": str(exc),
            }, observer=self._observer)
            await self._note_delivery_fault(self._signal_key(signal), "signal_delivery_failed")
            await self._request_doubao_reconnect("signal_delivery_failed")

    def _note_signal_delivered(self, signal: AsrSignal) -> None:
        if signal.kind in {"speech_final", "speech_aborted"} and signal.start_timestamp_ms == self._presentation_start_ts:
            self._presentation_start_ts = None

    async def _accept_delivery_receipt(self, signal: AsrSignal, receipt: AsrDeliveryReceipt | None) -> None:
        # Legacy SDK sinks returning None retain their previous callback contract.
        receipt = receipt or AsrDeliveryReceipt(accepted=True, terminal_delivered=signal.kind in {"speech_final", "speech_aborted"})
        if receipt.terminal_delivered:
            self._pending_terminals.pop(self._signal_key(signal), None)
            self._note_signal_delivered(signal)
        elif receipt.reason in {"old_generation", "closed_utterance", "unmatched_utterance", "utterance_id", "text_replay"}:
            self._pending_terminals.pop(self._signal_key(signal), None)
        if receipt.fault:
            await self._note_delivery_fault(self._signal_key(signal), receipt.reason)
        elif signal.kind == "speech_final" and receipt.accepted and receipt.terminal_delivered and signal.text.strip():
            if self._delivery_outage_id:
                await self._publish_delivery_health("recognized", "result_delivered")
            self._delivery_failures = 0
            self._delivery_outage_id = ""
            self._delivery_announced = False

    async def _publish_delivery_health(self, status: str, reason: str) -> None:
        payload = {"provider": self._provider_name, "status": status, "reason": reason,
                   "outage_id": self._delivery_outage_id, "failures": self._delivery_failures,
                   "generation": self.generation, "health_scope": "delivery"}
        emit_event("perception", "asr_delivery_health", payload, observer=self._observer)
        if self._on_health_changed is not None:
            try:
                await asyncio.wait_for(self._on_health_changed(payload), timeout=0.5)
            except Exception:
                logger.exception("ASR delivery health callback failed")

    async def _note_delivery_fault(self, key: str, reason: str) -> None:
        if key in self._delivery_fault_keys:
            return
        self._delivery_fault_keys.append(key)
        self._delivery_failures += 1
        if not self._delivery_outage_id:
            self._delivery_outage_id = f"delivery:{time.monotonic_ns()}"
        if self._delivery_failures >= self._delivery_failure_threshold and not self._delivery_announced:
            self._delivery_announced = True
            await self._publish_delivery_health("failed", reason)

    async def _handle_health_changed(self, payload: dict[str, Any]) -> None:
        if payload["status"] == "retrying":
            self._audio_queue.discard_audio()
            self._drop_audio_before_ts = self._last_capture_audio_ts
            while not self._provider_events.empty():
                self._provider_events.get_nowait()
            while not self._signal_queue.empty():
                self._signal_queue.get_nowait()
            self._reset_result_wait()
            if self._active_start_ts is not None:
                await self._abort_active("provider_retrying")
            elif self._presentation_start_ts is not None:
                await self._emit_abort_window(
                    self._presentation_start_ts, self._latest_audio_ts, reason="provider_retrying",
                )
        payload = dict(payload)
        if self._delivery_outage_id:
            payload["outage_id"] = self._delivery_outage_id
            payload["recognition_pending"] = True
        if self._on_health_changed is not None:
            await self._on_health_changed(payload)

    async def _run_disconnected_until_retry(self) -> None:
        retry = asyncio.create_task(asyncio.sleep(1.0))
        wake = asyncio.create_task(self._wake.wait())
        audio = asyncio.create_task(self._audio_queue.get())
        try:
            while not self._closed and self._enabled:
                done, _ = await asyncio.wait({retry, wake, audio}, return_when=asyncio.FIRST_COMPLETED)
                if retry in done:
                    return
                if wake in done:
                    self._wake.clear()
                    if not self._enabled or self._closed or self._closing:
                        return
                    wake = asyncio.create_task(self._wake.wait())
                if audio in done:
                    packet = audio.result()
                    if packet is None:
                        self._closed = True
                        return
                    if isinstance(packet, _FinalizePacket):
                        await self._abort_finalize_packet(
                            packet,
                            suffix="provider_disconnected",
                        )
                    else:
                        self._record_packet(packet)
                    await self._flush_expired()
                    audio = asyncio.create_task(self._audio_queue.get())
        finally:
            for task in (retry, wake, audio):
                if not task.done():
                    task.cancel()
            await asyncio.gather(retry, wake, audio, return_exceptions=True)

    async def _handle_audio(self, packet: _AudioPacket) -> None:
        started_at = time.monotonic()
        queue_wait_ms = max(0.0, (started_at - packet.queued_at) * 1000)
        self._record_packet(packet)
        processed = self._preprocessor.process(packet.data, packet.sample_rate)
        self._record_audio_diagnostics(packet, processed)
        send_started_at = time.monotonic()
        status = "ok"
        try:
            sent = await self._session.send_audio(processed)
            if sent is False:
                status = "disconnected"
            elif self._speech_activity is not None and packet.generation == self.generation:
                self._record_speech_activity(packet, processed)
        except asyncio.TimeoutError:
            status = "timeout"
            logger.warning(
                "ASR audio send timeout provider=%s session=%s timestamp_ms=%s "
                "queued_audio=%s active_start=%s",
                self._provider_name,
                packet.session_id,
                packet.timestamp_ms,
                self._audio_queue.qsize(),
                self._active_start_ts,
            )
            await self._expire_state()
        except Exception as exc:
            status = "error"
            if not is_connection_closed_error(exc):
                raise
        finally:
            now = time.monotonic()
            timings = {
                "queue_wait_ms": queue_wait_ms,
                "prepare_ms": (send_started_at - started_at) * 1000,
                "send_call_ms": (now - send_started_at) * 1000,
            }
            self._pipeline_packets += 1
            for key, value in timings.items():
                self._pipeline_maxima[key] = max(self._pipeline_maxima.get(key, 0), value)
            if now - self._last_pipeline_log_at >= 2.0 or status != "ok":
                emit_event("perception", "asr_audio_pipeline", {
                    "provider": self._provider_name,
                    "session_id": packet.session_id,
                    "status": status,
                    "audio_source_ts": packet.timestamp_ms,
                    "queued_timestamp_ms": packet.queued_timestamp_ms,
                    # Signed: browser and backend clocks may differ.
                    "source_to_enqueue_ms": packet.queued_timestamp_ms - packet.timestamp_ms,
                    "send_completed_timestamp_ms": int(time.time() * 1000),
                    "chunk_ms": _pcm_duration_ms(processed, packet.sample_rate),
                    "queued_audio": self._audio_queue.audio_size,
                    "dropped_audio_packets": self._audio_queue.audio_packets_dropped,
                    "buffer_stream_audio_ms": self._buffer.sent_audio_ms,
                    "provider_stream_audio_ms": getattr(self._session, "sent_audio_ms", None),
                    "window_packets": self._pipeline_packets,
                    **{key: round(value, 2) for key, value in timings.items()},
                    **{f"max_{key}": round(value, 2) for key, value in self._pipeline_maxima.items()},
                }, observer=self._observer)
                self._last_pipeline_log_at = now
                self._pipeline_maxima.clear()
                self._pipeline_packets = 0

    async def _handle_finalize(self, packet: _FinalizePacket) -> None:
        self._latest_session_id = packet.session_id or self._latest_session_id
        if self._session is None or not getattr(self._session, "ready", True):
            await self._abort_finalize_packet(
                packet,
                suffix="provider_unavailable",
            )
            return
        session, generation = self._session, self.generation
        if self._use_doubao:
            # Doubao exposes server-side endpointing rather than a reusable
            # per-utterance commit. A synthetic silence tail finalizes the
            # current utterance without dropping it or closing the session.
            no_new_audio = self._latest_audio_ts <= self._last_closed_audio_ts
            if self._active_start_ts is None and (
                no_new_audio
                or not bool(getattr(self._session, "has_unfinalized", False))
            ):
                self._emit_finalize_event(
                    "asr_finalize_noop",
                    packet=packet,
                    reason="no_open_utterance",
                )
                return
            if self._pending_finalize is not None:
                self._emit_finalize_event(
                    "asr_finalize_deduplicated",
                    packet=packet,
                    reason="boundary_already_pending",
                    pending_boundary_id=self._pending_finalize.boundary_id,
                )
                return
            end_ts = max(0, self._latest_audio_ts)
            start_ts = self._active_start_ts or self._health_speech_start_ts or max(
                0,
                end_ts - self._silence_duration_ms,
            )
            duration_ms = max(200, self._silence_duration_ms + 100)
            boundary = _PendingFinalize(
                session_id=self._latest_session_id,
                reason=packet.reason,
                boundary_id=packet.boundary_id,
                start_ts=start_ts,
                end_ts=max(start_ts, end_ts),
                stream_end_offset_ms=(
                    int(getattr(self._session, "sent_audio_ms", 0))
                    + duration_ms
                ),
                requested_at=packet.queued_at,
                requested_timestamp_ms=packet.queued_timestamp_ms,
            )
            self._pending_finalize = boundary
            queue_wait_ms = max(0, int((time.monotonic() - packet.queued_at) * 1000))
            silence = b"\x00\x00" * (
                self._sample_rate * duration_ms // 1000
            )
            self._emit_finalize_event(
                "asr_finalize_requested",
                packet=packet,
                reason=packet.reason,
                start_ts=start_ts,
                end_ts=end_ts,
                tail_ms=duration_ms,
                queue_wait_ms=queue_wait_ms,
                queued_timestamp_ms=packet.queued_timestamp_ms,
            )
            self._buffer.record(
                silence,
                session_id=self._latest_session_id,
                # Stay in the capture clock domain. Mixing wall-clock time
                # here would stretch replayed/browser utterance windows.
                timestamp_ms=self._latest_audio_ts + duration_ms,
                sample_rate=self._sample_rate,
                duration_ms=duration_ms,
                synthetic=True,
            )
            try:
                sent = await session.send_audio(silence)
            except Exception:
                # A cancelled old write cannot mutate the next generation's boundary.
                if generation != self.generation or self._pending_finalize is not boundary:
                    return
                self._pending_finalize = None
                await self._abort_finalize_packet(packet, suffix="tail_send_failed")
                await self._request_doubao_reconnect("finalize_tail_send_failed")
                return
            if generation != self.generation:
                return
            if sent is False and self._pending_finalize is boundary:
                self._pending_finalize = None
                await self._abort_finalize_packet(packet, suffix="provider_unavailable")
            return
        if self._active_start_ts is not None:
            start_ts = self._active_start_ts
            end_ts = max(start_ts, self._latest_audio_ts or start_ts)
            await self._emit_speech_stopped(
                start_ts,
                end_ts,
                reason=packet.reason,
            )
        await self._session.commit()

    def _emit_finalize_event(
        self,
        event_type: str,
        *,
        packet: _FinalizePacket | None = None,
        boundary: _PendingFinalize | None = None,
        reason: str,
        **extra: Any,
    ) -> None:
        current = boundary or self._pending_finalize
        session_id = (
            packet.session_id
            if packet is not None
            else current.session_id
            if current is not None
            else self._latest_session_id
        )
        boundary_id = (
            packet.boundary_id
            if packet is not None
            else current.boundary_id
            if current is not None
            else 0
        )
        emit_event(
            "perception",
            event_type,
            {
                "provider": self._provider_name,
                "session_id": session_id,
                "boundary_id": boundary_id,
                "reason": str(reason or ""),
                **extra,
            },
            observer=self._observer,
        )

    async def _abort_finalize_packet(
        self,
        packet: _FinalizePacket,
        *,
        suffix: str,
    ) -> None:
        reason = f"{packet.reason}:{suffix}"
        if self._active_start_ts is not None:
            await self._abort_active(reason)
            return
        end_ts = max(0, self._latest_audio_ts)
        if end_ts <= self._last_closed_audio_ts:
            self._emit_finalize_event(
                "asr_finalize_noop",
                packet=packet,
                reason="no_open_utterance",
            )
            return
        start_ts = max(0, end_ts - self._silence_duration_ms)
        await self._emit_abort_window(
            start_ts,
            end_ts,
            reason=reason,
            extra_metadata={"finalize_boundary_id": packet.boundary_id},
        )

    def _record_packet(self, packet: _AudioPacket) -> None:
        duration_ms = _pcm_duration_ms(packet.data, packet.sample_rate)
        self._buffer.record(
            packet.data,
            session_id=packet.session_id,
            timestamp_ms=packet.timestamp_ms,
            sample_rate=packet.sample_rate,
            duration_ms=duration_ms,
            received_at=packet.received_at or packet.queued_at,
            capture_age_ms=packet.capture_age_ms,
        )
        self._latest_audio_ts = packet.timestamp_ms
        self._latest_session_id = packet.session_id

    def _reset_result_wait(self) -> None:
        self._awaiting_result_since = None
        self._health_speech_start_ts = None
        if self._speech_activity is not None:
            self._speech_activity.reset()

    def _record_speech_activity(self, packet: _AudioPacket, processed: bytes | memoryview) -> None:
        activity = self._speech_activity
        if activity is None:
            return
        normalized, _ = normalize_pcm(processed, source_rate=packet.sample_rate,
                                      target_rate=activity.sample_rate)
        now = time.monotonic()
        activity.process(normalized, now=now)
        if activity.started_at is not None and self._health_speech_start_ts is None:
            self._health_speech_start_ts = max(0, packet.timestamp_ms - round((now - activity.started_at) * 1000))
            emit_event("perception", "asr_local_speech_confirmed", {
                "provider": self._provider_name, "start_ts": self._health_speech_start_ts,
                "min_voiced_ms": activity.min_voiced_ms,
            }, observer=self._observer)

    def _record_audio_diagnostics(
        self,
        packet: _AudioPacket,
        processed: bytes | memoryview,
    ) -> None:
        self._audio_packets += 1
        self._audio_bytes += packet.data.nbytes
        input_rms, input_peak = _pcm_levels(packet.data)
        output_rms, output_peak = _pcm_levels(processed)
        zeroed = bool(packet.data.nbytes and output_peak == 0.0)
        if zeroed:
            self._audio_zeroed_packets += 1
        now = time.monotonic()
        if (
            self._audio_packets - self._last_audio_log_packet < _AUDIO_LOG_PACKET_INTERVAL
            and now - self._last_audio_log_at < _AUDIO_LOG_INTERVAL_SEC
        ):
            return
        self._last_audio_log_at = now
        self._last_audio_log_packet = self._audio_packets
        logger.info(
            "ASR audio flowing provider=%s session=%s packets=%s bytes=%s "
            "chunk_bytes=%s chunk_ms=%s input_rms=%.5f input_peak=%.5f "
            "output_rms=%.5f output_peak=%.5f preprocessor_zeroed=%s "
            "zeroed_packets=%s queued_audio=%s active_start=%s latest_audio_ts=%s",
            self._provider_name,
            packet.session_id,
            self._audio_packets,
            self._audio_bytes,
            packet.data.nbytes,
            _pcm_duration_ms(packet.data, packet.sample_rate),
            input_rms,
            input_peak,
            output_rms,
            output_peak,
            zeroed,
            self._audio_zeroed_packets,
            self._audio_queue.qsize(),
            self._active_start_ts,
            self._latest_audio_ts,
        )

    async def _handle_provider_event(self, event: dict[str, Any]) -> None:
        event_type = str(event.get("type") or "")
        if event_type in {"client.open", "session.finished"}:
            return
        if event_type in {
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "conversation.item.input_audio_transcription.completed",
        }:
            logger.info(
                "ASR provider event provider=%s type=%s session=%s audio_ts=%s "
                "active_start=%s text_present=%s",
                self._provider_name,
                event_type,
                self._latest_session_id,
                self._latest_audio_ts,
                self._active_start_ts,
                bool(str(event.get("transcript") or event.get("text") or event.get("stash") or "").strip()),
            )
        if event_type == "client.close":
            if not self._stopping and await self._session.reconnect():
                await self._on_reconnected()
            return
        if event_type == "input_audio_buffer.speech_started":
            self._active_start_ts = self._event_timestamp(event, start=True)
            self._active_started_at = time.monotonic()
            await self._emit_speech_start(self._active_start_ts)
            return
        if event_type == "input_audio_buffer.speech_stopped":
            end_ts = self._event_timestamp(event, start=False)
            start_ts = self._active_start_ts or max(0, end_ts - self._silence_duration_ms)
            end_ts = max(start_ts, end_ts)
            await self._emit_speech_stopped(
                start_ts,
                end_ts,
                reason="provider_vad_stopped",
            )
            if self._forced_window is not None:
                self._forced_window = (start_ts, end_ts)
                self._forced_window_queued_at = time.monotonic()
            else:
                self._pending_windows.append((start_ts, end_ts, time.monotonic()))
            self._active_start_ts = None
            self._active_started_at = None
            return
        if event_type == "conversation.item.input_audio_transcription.text":
            partial = str(event.get("stash") or event.get("text") or "").strip()
            if partial:
                await self._emit_signal(AsrSignal(
                    kind="speech_partial",
                    session_id=self._latest_session_id,
                    timestamp_ms=self._latest_audio_ts,
                    start_timestamp_ms=self._active_start_ts or 0,
                    text=partial,
                ))
            return
        if event_type == "conversation.item.input_audio_transcription.completed":
            await self._handle_final(event)

    async def _handle_final(self, event: dict[str, Any]) -> None:
        transcript = str(event.get("transcript") or event.get("text") or "").strip()
        if not transcript:
            logger.warning(
                "ASR provider returned empty final provider=%s session=%s "
                "latest_audio_ts=%s pending_windows=%s forced_window=%s",
                self._provider_name,
                self._latest_session_id,
                self._latest_audio_ts,
                len(self._pending_windows),
                self._forced_window is not None,
            )
        provider_window_wait_ms = 0
        if self._pending_windows:
            start_ts, end_ts, stopped_at = self._pending_windows.popleft()
            provider_window_wait_ms = max(
                0, int((time.monotonic() - stopped_at) * 1000)
            )
            self._forced_window = None
            self._forced_window_queued_at = None
        elif self._forced_window is not None:
            start_ts, end_ts = self._forced_window
            self._forced_window = None
            self._forced_window_queued_at = None
        else:
            end_ts = self._latest_audio_ts
            start_ts = self._active_start_ts or max(0, end_ts - self._silence_duration_ms)
            self._active_start_ts = None
            self._active_started_at = None
        await self._publish_final(
            start_ts,
            end_ts,
            transcript,
            extra_metadata={
                "provider_final_wait_ms": max(
                    0, provider_window_wait_ms
                ),
            },
        )

    async def _on_doubao_start(self, start_offset_ms: int) -> None:
        start_offset_ms = max(0, int(start_offset_ms))
        if self._active_start_ts is not None:
            return
        logger.info(
            "ASR Doubao speech started session=%s start_offset_ms=%s "
            "latest_audio_ts=%s stream_audio_ms=%s",
            self._latest_session_id,
            start_offset_ms,
            self._latest_audio_ts,
            self._buffer.sent_audio_ms,
        )
        if (
            start_offset_ms in self._closed_doubao_start_offsets
            or start_offset_ms < self._closed_doubao_until_offset
        ):
            emit_event(
                "perception",
                "asr_stale_start_ignored",
                {
                    "provider": self._provider_name,
                    "session_id": self._latest_session_id,
                    "start_offset_ms": start_offset_ms,
                },
                observer=self._observer,
            )
            return
        start_ts = self._buffer.map_offset_to_timestamp(max(0, start_offset_ms), boundary="start")
        if start_ts is None:
            start_ts = max(0, self._latest_audio_ts - _EVENT_TS_FALLBACK_MS)
        self._doubao_active_start_offset = start_offset_ms
        self._active_start_ts = start_ts
        self._active_started_at = time.monotonic()
        if self._speech_activity is not None:
            self._speech_activity.mark_provider_speech(self._active_started_at)
            self._health_speech_start_ts = start_ts
        await self._emit_speech_start(start_ts)

    def _doubao_result_metadata(
        self, end_offset_ms: int, timing: dict[str, Any] | None,
    ) -> dict[str, Any]:
        timing = timing or self._doubao_response_timing()
        received_at = timing["provider_received_at"]
        age_ms = self._buffer.result_age_ms(end_offset_ms, now=received_at)
        return {
            "provider_received_timestamp_ms": timing["provider_received_timestamp_ms"],
            "provider_result_queue_ms": round(max(0.0, time.monotonic() - received_at) * 1000, 2),
            "provider_end_offset_ms": end_offset_ms,
            **({"provider_result_age_ms": round(age_ms, 2)} if age_ms is not None else {}),
        }

    async def _on_doubao_partial(
        self, start_offset_ms: int, end_offset_ms: int, text: str,
        timing: dict[str, Any] | None = None,
    ) -> None:
        if (
            not text.strip()
            or start_offset_ms in self._closed_doubao_start_offsets
            or end_offset_ms <= self._closed_doubao_until_offset
            or self._active_start_ts is None
            or self._doubao_active_start_offset != start_offset_ms
        ):
            return
        end_ts = self._buffer.map_offset_to_timestamp(end_offset_ms)
        fallback_reason = "" if end_ts is not None else "doubao_offset_mapping_missing"
        if end_ts is None:
            end_ts = self._latest_audio_ts
        end_ts = max(self._active_start_ts, end_ts)
        now_ms = int(time.time() * 1000)
        metadata = {
            "provider": self._provider_name,
            "mode": self._asr_mode,
            "asr_partial_timestamp_ms": now_ms,
            **self._doubao_result_metadata(end_offset_ms, timing),
            # A partial's end offset is the current hypothesis endpoint,
            # not the eventual speech end. Preserve signed clock deltas.
            "audio_end_to_partial_ms": now_ms - end_ts,
            "timestamp_fallback_reason": fallback_reason,
        }
        emit_event("perception", "asr_partial_diagnostics", {
            "session_id": self._latest_session_id,
            "asr_generation": self.generation,
            "start_ts": self._active_start_ts,
            "end_ts": end_ts,
            **metadata,
        }, observer=self._observer)
        await self._emit_signal(AsrSignal(
            kind="speech_partial",
            session_id=self._latest_session_id,
            timestamp_ms=end_ts,
            start_timestamp_ms=self._active_start_ts,
            end_timestamp_ms=end_ts,
            text=text,
            metadata=metadata,
        ))

    async def _on_doubao_utterance(
        self,
        start_offset_ms: int,
        end_offset_ms: int,
        text: str,
        timing: dict[str, Any] | None = None,
    ) -> None:
        start_offset_ms = max(0, int(start_offset_ms))
        logger.info(
            "ASR Doubao utterance received session=%s offsets=%s-%s "
            "text_present=%s",
            self._latest_session_id,
            start_offset_ms,
            int(end_offset_ms),
            bool(str(text or '').strip()),
        )
        if (
            start_offset_ms in self._closed_doubao_start_offsets
            or int(end_offset_ms) <= self._closed_doubao_until_offset
        ):
            emit_event(
                "perception",
                "asr_stale_final_ignored",
                {
                    "provider": self._provider_name,
                    "session_id": self._latest_session_id,
                    "start_offset_ms": start_offset_ms,
                    "end_offset_ms": int(end_offset_ms),
                    "text": str(text or ""),
                },
                observer=self._observer,
            )
            return
        active_offset = self._doubao_active_start_offset
        if active_offset is not None and int(end_offset_ms) <= active_offset:
            return
        result_age_ms = self._buffer.result_age_ms(int(end_offset_ms))
        start_ts = self._buffer.map_offset_to_timestamp(max(0, start_offset_ms), boundary="start")
        end_ts = self._buffer.map_offset_to_timestamp(max(start_offset_ms, end_offset_ms))
        fallback_reason = ""
        if start_ts is None or end_ts is None:
            fallback_reason = "doubao_offset_mapping_missing"
            end_ts = max(
                0,
                self._latest_audio_ts or int(time.time() * 1000),
            )
            start_ts = self._active_start_ts or max(
                0,
                end_ts - self._silence_duration_ms,
            )
        elif result_age_ms is None or not self._buffer.has_offsets(start_offset_ms, end_offset_ms):
            fallback_reason = "doubao_audio_range_missing"
        emit_event("perception", "asr_offset_mapping", {
            "provider": self._provider_name,
            "session_id": self._latest_session_id,
            "start_offset_ms": start_offset_ms,
            "end_offset_ms": end_offset_ms,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "latest_audio_ts": self._latest_audio_ts,
            "buffer_stream_audio_ms": self._buffer.sent_audio_ms,
            "queued_audio": self._audio_queue.audio_size,
            "timestamp_fallback_reason": fallback_reason,
        }, observer=self._observer)
        # Doubao invokes on_utterance only for a definite utterance.  Keep this
        # callback atomic: publishing a separate stopped event
        # here would make the provider receive loop wait on downstream
        # lifecycle handling before it can deliver the final transcript.
        if self._active_start_ts is not None:
            start_ts = self._active_start_ts
        boundary = self._pending_finalize
        self._pending_finalize = None
        self._active_start_ts = None
        self._active_started_at = None
        self._doubao_active_start_offset = None
        await self._publish_final(
            start_ts,
            max(start_ts, end_ts),
            text,
            extra_metadata=(
                {
                    **({"result_age_ms": round(result_age_ms)} if result_age_ms is not None else {}),
                    **self._doubao_result_metadata(int(end_offset_ms), timing),
                    **(
                        {"timestamp_fallback_reason": fallback_reason}
                        if fallback_reason
                        else {}
                    ),
                    **(
                        {
                            "finalize_reason": boundary.reason,
                            "finalize_boundary_id": boundary.boundary_id,
                            "finalize_wait_ms": max(
                                0,
                                int((time.monotonic() - boundary.requested_at) * 1000),
                            ),
                            "finalize_requested_timestamp_ms": boundary.requested_timestamp_ms,
                        }
                        if boundary is not None
                        else {}
                    ),
                }
            ),
        )
        if boundary is not None:
            finalize_wait_ms = max(
                0, int((time.monotonic() - boundary.requested_at) * 1000)
            )
            self._emit_finalize_event(
                "asr_finalize_completed",
                boundary=boundary,
                reason="provider_transcript_final",
                transcript_empty=not bool(str(text or "").strip()),
                finalize_wait_ms=finalize_wait_ms,
                finalize_requested_timestamp_ms=boundary.requested_timestamp_ms,
            )

    async def _on_doubao_stream_finalized(
        self,
        end_offset_ms: int,
        utterance_emitted: bool,
    ) -> None:
        """Close a manual boundary even when Doubao returns no transcript."""
        # A definite utterance callback already closed (or deliberately
        # rejected) this provider response.  Never let its trailing final flag
        # close a newer active utterance.
        if utterance_emitted:
            return
        boundary = self._pending_finalize
        if boundary is None:
            return

        self._pending_finalize = None
        self._active_start_ts = None
        self._active_started_at = None
        self._doubao_active_start_offset = None
        await self._publish_final(
            boundary.start_ts,
            boundary.end_ts,
            "",
            extra_metadata={
                "finalize_reason": boundary.reason,
                "finalize_boundary_id": boundary.boundary_id,
                "provider_end_offset_ms": int(end_offset_ms),
                "provider_empty_final": True,
                "finalize_wait_ms": max(
                    0, int((time.monotonic() - boundary.requested_at) * 1000)
                ),
                "finalize_requested_timestamp_ms": boundary.requested_timestamp_ms,
            },
        )
        self._emit_finalize_event(
            "asr_finalize_completed",
            boundary=boundary,
            reason="provider_empty_final",
            transcript_empty=True,
            finalize_wait_ms=max(
                0, int((time.monotonic() - boundary.requested_at) * 1000)
            ),
            finalize_requested_timestamp_ms=boundary.requested_timestamp_ms,
        )

    async def _publish_final(
        self,
        start_ts: int,
        end_ts: int,
        transcript: str,
        *,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self._last_closed_audio_ts = max(
            self._last_closed_audio_ts,
            int(end_ts or 0),
        )
        audio = self._buffer.take_for_range(
            start_ts,
            end_ts,
            margin_ms=self._silence_duration_ms,
        )
        now_ms = int(time.time() * 1000)
        metadata = {
            "provider": self._provider_name,
            "mode": self._asr_mode,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "asr_final_timestamp_ms": now_ms,
            "partial_enabled": self._partial_enabled,
            "speech_end_to_final_ms": max(0, now_ms - int(end_ts or 0)),
            "speech_end_to_final_raw_ms": now_ms - int(end_ts or 0),
            "voiced_ms": max(0, end_ts - start_ts),
            "provider_final_timestamp_ms": now_ms,
            **dict(extra_metadata or {}),
        }
        if "provider_received_timestamp_ms" in metadata:
            metadata["speech_end_to_provider_result_ms"] = (
                metadata["provider_received_timestamp_ms"] - end_ts
            )
        logger.info(
            "ASR final provider=%s mode=%s session=%s window=%s-%s "
            "text_present=%s text_len=%s audio_bytes=%s final_latency_ms=%s",
            self._provider_name,
            self._asr_mode,
            self._latest_session_id,
            start_ts,
            end_ts,
            bool(transcript),
            len(transcript),
            audio.byte_length if audio is not None else 0,
            metadata["speech_end_to_final_ms"],
        )
        emit_event(
            "perception",
            "asr_final_diagnostics",
            {
                "provider": self._provider_name,
                "mode": self._asr_mode,
                "session_id": self._latest_session_id,
                "asr_generation": self.generation,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "asr_final_timestamp_ms": now_ms,
                "partial_enabled": self._partial_enabled,
                "speech_end_to_final_ms": metadata["speech_end_to_final_ms"],
                "speech_end_to_final_raw_ms": metadata["speech_end_to_final_raw_ms"],
                **{key: metadata[key] for key in (
                    "provider_received_timestamp_ms", "speech_end_to_provider_result_ms",
                    "provider_result_queue_ms", "provider_result_age_ms", "result_age_ms",
                    "provider_end_offset_ms", "timestamp_fallback_reason",
                ) if key in metadata},
                "provider_final_wait_ms": metadata.get("provider_final_wait_ms", 0),
                "finalize_wait_ms": metadata.get("finalize_wait_ms", 0),
                "finalize_requested_timestamp_ms": metadata.get(
                    "finalize_requested_timestamp_ms", 0
                ),
                "voiced_ms": metadata["voiced_ms"],
                "text_present": bool(transcript),
            },
            observer=self._observer,
        )
        if not transcript:
            metadata["fallback_reason"] = "empty_transcript"
        # A completed ASR utterance always emits speech_final, including when
        # transcription is empty.  Empty finals close the listening lifecycle
        # without preempting a running task or starting a new decision.
        await self._emit_signal(AsrSignal(
            kind="speech_final",
            session_id=self._latest_session_id,
            timestamp_ms=end_ts,
            start_timestamp_ms=start_ts,
            end_timestamp_ms=end_ts,
            text=transcript,
            audio=audio,
            metadata=metadata,
        ))

    async def _emit_speech_start(self, start_ts: int) -> None:
        self._presentation_start_ts = start_ts
        await self._emit_signal(AsrSignal(
            kind="speech_start",
            session_id=self._latest_session_id,
            timestamp_ms=start_ts,
            start_timestamp_ms=start_ts,
        ))

    async def _emit_speech_stopped(
        self,
        start_ts: int,
        end_ts: int,
        *,
        reason: str,
    ) -> None:
        self._last_closed_audio_ts = max(
            self._last_closed_audio_ts,
            int(end_ts or 0),
        )
        await self._emit_signal(AsrSignal(
            kind="speech_stopped",
            session_id=self._latest_session_id,
            timestamp_ms=end_ts,
            start_timestamp_ms=start_ts,
            end_timestamp_ms=end_ts,
            metadata={
                "provider": self._provider_name,
                "mode": self._asr_mode,
                "reason": str(reason or "speech_stopped"),
            },
        ))

    async def _abort_active(self, reason: str) -> None:
        if self._active_start_ts is None:
            return
        start_ts = self._active_start_ts
        end_ts = max(start_ts, self._latest_audio_ts or start_ts)
        if self._doubao_active_start_offset is not None:
            self._closed_doubao_start_offsets.append(
                self._doubao_active_start_offset
            )
        self._active_start_ts = None
        self._active_started_at = None
        self._doubao_active_start_offset = None
        self._pending_finalize = None
        await self._emit_abort_window(start_ts, end_ts, reason=reason)

    async def _emit_abort_window(
        self,
        start_ts: int,
        end_ts: int,
        *,
        reason: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        await self._emit_signal(AsrSignal(
            kind="speech_aborted",
            session_id=self._latest_session_id,
            timestamp_ms=end_ts,
            start_timestamp_ms=start_ts,
            end_timestamp_ms=end_ts,
            metadata={
                "provider": self._provider_name,
                "mode": self._asr_mode,
                "reason": str(reason or "speech_aborted"),
                **dict(extra_metadata or {}),
            },
        ))

    async def _emit_direct_audio(
        self,
        *,
        session_id: str,
        timestamp_ms: int,
        data: bytes | memoryview,
        sample_rate: int,
        reason: str,
    ) -> None:
        duration_ms = _pcm_duration_ms(data, sample_rate)
        from main_agent.contracts import AudioBufferRef

        await self._emit_signal(AsrSignal(
            kind="audio",
            session_id=session_id or "default",
            timestamp_ms=int(timestamp_ms or 0),
            start_timestamp_ms=max(0, int(timestamp_ms or 0) - duration_ms),
            end_timestamp_ms=int(timestamp_ms or 0),
            audio=AudioBufferRef(
                (data,),
                sample_rate=sample_rate,
                start_timestamp_ms=max(0, int(timestamp_ms or 0) - duration_ms),
                end_timestamp_ms=int(timestamp_ms or 0),
            ),
            metadata={"fallback_reason": reason},
        ))

    async def _flush_expired(self) -> None:
        if self._speech_activity is not None and self._speech_activity.started_at is not None:
            return
        if self._active_start_ts is not None or self._pending_finalize is not None or self._finalize_deadlines or self._pending_terminals:
            return
        while True:
            expired = self._buffer.take_expired(timeout_sec=self._result_timeout_sec)
            if expired is None:
                return
            session_id, audio = expired
            await self._emit_signal(AsrSignal(
                kind="audio",
                session_id=session_id,
                timestamp_ms=audio.end_timestamp_ms,
                start_timestamp_ms=audio.start_timestamp_ms,
                end_timestamp_ms=audio.end_timestamp_ms,
                audio=audio,
                metadata={"fallback_reason": "asr_result_timeout"},
            ))

    async def _flush_all(self, reason: str) -> None:
        for session_id, audio in self._buffer.take_all():
            await self._emit_signal(AsrSignal(
                kind="audio",
                session_id=session_id,
                timestamp_ms=audio.end_timestamp_ms,
                start_timestamp_ms=audio.start_timestamp_ms,
                end_timestamp_ms=audio.end_timestamp_ms,
                audio=audio,
                metadata={"fallback_reason": reason},
            ))

    async def _drain_audio_queue_to_buffer(self) -> None:
        while True:
            try:
                packet = self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if packet is None:
                continue
            if isinstance(packet, _FinalizePacket):
                await self._abort_finalize_packet(
                    packet,
                    suffix="asr_not_running",
                )
            else:
                self._record_packet(packet)

    def _event_timestamp(self, event: dict[str, Any], *, start: bool) -> int:
        names = (
            ("audio_start_ms", "start_ms", "speech_start_ms")
            if start
            else ("audio_end_ms", "end_ms", "speech_end_ms")
        )
        for name in names:
            try:
                offset = int(event[name])
            except (KeyError, TypeError, ValueError):
                continue
            mapped = self._buffer.map_offset_to_timestamp(offset, boundary="start" if start else "end")
            if mapped is not None:
                return mapped
        return (
            max(0, self._latest_audio_ts - _EVENT_TS_FALLBACK_MS)
            if start
            else self._latest_audio_ts
        )

    async def _handle_idle(self) -> None:
        if self._session is None:
            return
        if self._use_doubao:
            if await self._session.keepalive():
                duration_ms = 100
                silence = b"\x00\x00" * (self._sample_rate * duration_ms // 1000)
                self._buffer.record(
                    silence,
                    session_id=self._latest_session_id,
                    timestamp_ms=int(time.time() * 1000),
                    sample_rate=self._sample_rate,
                    duration_ms=duration_ms,
                    synthetic=True,
                )
            return
        if self._active_start_ts is None:
            await self._session.keepalive_if_idle()
            return
        # A continuous SDK stream normally prevents this path. It remains as a
        # bounded force-commit for sparse browser audio submissions.
        if self._latest_audio_ts and time.time() * 1000 - self._latest_audio_ts < self._silence_duration_ms:
            return
        start_ts = self._active_start_ts
        end_ts = max(start_ts, self._latest_audio_ts or start_ts)
        await self._emit_speech_stopped(
            start_ts,
            end_ts,
            reason="sparse_audio_idle",
        )
        await self._session.commit()
        self._forced_window = (start_ts, end_ts)
        self._forced_window_queued_at = time.monotonic()
        self._active_start_ts = None
        self._active_started_at = None

    async def _expire_state(self) -> None:
        now = time.monotonic()
        for key, (signal, queued_at) in tuple(self._pending_terminals.items()):
            if now - queued_at <= self._signal_timeout_sec:
                continue
            self._pending_terminals.pop(key, None)
            if signal.metadata.get("asr_generation") != self.generation:
                continue
            await self._note_delivery_fault(key, "terminal_delivery_timeout")
            abort = replace(signal, kind="speech_aborted", text="", audio=None,
                            metadata={**signal.metadata, "reason": "terminal_delivery_timeout"})
            try:
                receipt = await asyncio.wait_for(self._on_signal(abort), timeout=self._signal_timeout_sec)
                await self._accept_delivery_receipt(abort, receipt)
            except Exception:
                pass
            await self._request_doubao_reconnect("terminal_delivery_timeout")
        if self._use_doubao and self._session is not None and getattr(self._session, "ready", False):
            activity = self._speech_activity
            started_at = self._active_started_at
            if activity is not None and activity.started_at is not None:
                started_at = min(started_at, activity.started_at) if started_at is not None else activity.started_at
            self._rotate_pending = self._rotate_pending or now - self._connected_at >= self._session_rotate_sec
            if started_at is not None and self._pending_finalize is None and not self._finalize_deadlines:
                if now - started_at >= self._max_utterance_sec or self._rotate_pending:
                    await self.finalize_active("session_rotate" if self._rotate_pending else "max_utterance")
            if self._rotate_pending and started_at is None and not self._finalize_deadlines and not self._pending_terminals and self._presentation_start_ts is None:
                await self._request_doubao_reconnect("session_rotate")
            if (started_at is not None and activity is not None and not activity.speaking(now)
                    and self._pending_finalize is None and not self._finalize_deadlines):
                self._awaiting_result_since = max(
                    activity.last_voice_at or started_at,
                    float(getattr(self._session, "last_recognition_progress_at", 0)),
                )
                if now - self._awaiting_result_since > self._result_timeout_sec:
                    emit_event("perception", "asr_result_progress_timeout", {
                        "provider": self._provider_name, "start_ts": self._health_speech_start_ts,
                        "wait_ms": round((now - self._awaiting_result_since) * 1000),
                        "cloud_speech_started": self._active_start_ts is not None,
                    }, observer=self._observer)
                    self._reset_result_wait()
                    await self._abort_active("result_progress_timeout")
                    await self._request_doubao_reconnect("result_progress_timeout")
        boundary = self._pending_finalize
        if (
            boundary is not None
            and now - boundary.requested_at > self._finalize_timeout_sec
        ):
            self._pending_finalize = None
            self._closed_doubao_until_offset = max(
                self._closed_doubao_until_offset,
                boundary.stream_end_offset_ms,
            )
            self._emit_finalize_event(
                "asr_finalize_timeout",
                boundary=boundary,
                reason=boundary.reason,
                timeout_ms=round(self._finalize_timeout_sec * 1000),
            )
            if self._active_start_ts is not None:
                await self._abort_active(f"{boundary.reason}:finalize_timeout")
            else:
                await self._emit_abort_window(
                    boundary.start_ts,
                    boundary.end_ts,
                    reason=f"{boundary.reason}:finalize_timeout",
                    extra_metadata={
                        "finalize_boundary_id": boundary.boundary_id,
                    },
                )
            await self._request_doubao_reconnect("finalize_timeout")
        if (
            self._pending_finalize is None
            and not self._finalize_deadlines
            and self._active_start_ts is not None
            and self._active_started_at is not None
            and now - self._active_started_at > self._active_timeout_sec
        ):
            await self._abort_active("active_timeout")
            await self._request_doubao_reconnect("active_timeout")
        while self._pending_windows and now - self._pending_windows[0][2] > self._pending_timeout_sec:
            self._pending_windows.popleft()
        if (
            self._forced_window is not None
            and self._forced_window_queued_at is not None
            and now - self._forced_window_queued_at > self._pending_timeout_sec
        ):
            self._forced_window = None
            self._forced_window_queued_at = None

    async def _request_doubao_reconnect(self, reason: str) -> None:
        if not self._use_doubao or self._stopping or self._session is None:
            return
        reconnect = getattr(self._session, "reconnect", None)
        if not callable(reconnect):
            return
        if reason in {"result_progress_timeout", "finalize_timeout", "finalize_queue_timeout", "active_timeout", "signal_queue_overflow", "result_queue_overflow"}:
            await self._note_delivery_fault(f"reconnect:{self.generation}", reason)
        try:
            await reconnect(reason=str(reason or "watchdog_timeout"))
        except Exception as exc:
            logger.warning(
                "ASR active reconnect failed provider=%s reason=%s error=%s",
                self._provider_name,
                reason,
                exc,
            )
            emit_event(
                "perception",
                "realtime_asr_reconnect_request_failed",
                {
                    "provider": self._provider_name,
                    "reason": reason,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:300],
                },
                observer=self._observer,
            )

    async def _on_reconnected(self) -> None:
        self._connected_at = time.monotonic()
        self._rotate_pending = False
        await self._abort_active("provider_reconnected")
        self._pending_finalize = None
        self._doubao_active_start_offset = None
        self._closed_doubao_start_offsets.clear()
        self._closed_doubao_until_offset = 0
        self._last_closed_audio_ts = 0
        self._buffer.reset_stream_offsets()
        self._pending_windows.clear()
        self._forced_window = None
        self._forced_window_queued_at = None
        self._reset_result_wait()
        self._audio_queue.discard_audio()

    async def _finish_session(self) -> None:
        session = self._session
        if session is None:
            return
        self._stopping = True
        try:
            if not self._use_doubao:
                await session.end_session()
                await self._drain_provider_events()
            else:
                await session.end_session()
                deadline = asyncio.get_running_loop().time() + _ASR_DRAIN_TIMEOUT_SEC
                while (
                    bool(getattr(session, "has_unfinalized", False))
                    and asyncio.get_running_loop().time() < deadline
                ):
                    await asyncio.sleep(0.01)
                await self._drain_provider_events()
            deadline = time.monotonic() + _ASR_DRAIN_TIMEOUT_SEC
            while not self._signal_queue.empty() and time.monotonic() < deadline:
                signal = self._signal_queue.get_nowait()
                if signal.metadata.get("asr_generation") == int(getattr(session, "generation", 0)):
                    receipt = await asyncio.wait_for(self._on_signal(signal), timeout=self._signal_timeout_sec)
                    await self._accept_delivery_receipt(signal, receipt)
        except Exception:
            logger.exception("ASR session shutdown failed")
        finally:
            # A failed drain must still close the socket and cancel retry tasks.
            try:
                await session.close()
            finally:
                try:
                    await self._abort_active("provider_session_ended")
                finally:
                    self._session = None
                    self._stopping = False

    async def _drain_provider_events(self) -> None:
        deadline = asyncio.get_running_loop().time() + _ASR_DRAIN_TIMEOUT_SEC
        while asyncio.get_running_loop().time() < deadline:
            try:
                event = await asyncio.wait_for(
                    self._provider_events.get(),
                    timeout=_ASR_DRAIN_IDLE_SEC,
                )
            except asyncio.TimeoutError:
                return
            await self._handle_queued_provider_event(event)


def normalize_pcm(
    data: bytes | bytearray | memoryview,
    *,
    source_rate: int,
    target_rate: int,
) -> tuple[memoryview, int]:
    view = data if isinstance(data, memoryview) else memoryview(data)
    if not view.readonly:
        view = memoryview(bytes(view))
    view = view.cast("B") if view.format != "B" else view
    source_rate = max(1, int(source_rate or target_rate))
    target_rate = max(1, int(target_rate))
    if source_rate == target_rate or view.nbytes < 4:
        return view, target_rate
    usable = view[: view.nbytes - (view.nbytes % 2)]
    samples = np.frombuffer(usable, dtype=np.int16)
    if not samples.size:
        return memoryview(b""), target_rate
    duration = samples.size / float(source_rate)
    target_size = max(1, int(duration * target_rate))
    source_x = np.linspace(0.0, duration, num=samples.size, endpoint=False)
    target_x = np.linspace(0.0, duration, num=target_size, endpoint=False)
    resampled = np.interp(target_x, source_x, samples).astype(np.int16).tobytes()
    return memoryview(resampled), target_rate


def _pcm_duration_ms(data: bytes | memoryview, sample_rate: int) -> int:
    return int(len(data) * 1000 / (max(1, int(sample_rate)) * 2))


def _pcm_levels(data: bytes | memoryview) -> tuple[float, float]:
    """Return normalized RMS/peak for diagnostics without retaining audio."""
    if not data:
        return 0.0, 0.0
    view = data if isinstance(data, memoryview) else memoryview(data)
    usable = view.cast("B")[: view.nbytes - (view.nbytes % 2)]
    samples = np.frombuffer(usable, dtype=np.int16)
    if not samples.size:
        return 0.0, 0.0
    values = samples.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(values * values))), float(np.max(np.abs(values)))


def _normalized_threshold(value: Any) -> float:
    return max(0.0, min(1.0, float(value)))


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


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
