# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from copy import deepcopy
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import Any
from uuid import uuid4

from main_agent.contracts import CaptureEvent, CapturePort
from main_agent.contracts import AudioBufferRef, BrainInput, MediaValue
from main_agent.perception.asr import AsrFinalDedup, AsrProcessor, AsrSignal
from main_agent.perception.asr.contracts import AsrDeliveryReceipt
from main_agent.perception.audio_events import AudioIntentDetector
from main_agent.perception.config import AsrConfig, load_perception_config
from main_agent.perception.face import FaceProcessor
from main_agent.perception.frame import ImageFrameRef, frame_ref_from_capture
from main_agent.perception.gate import PerceptionGatePipeline
from main_agent.perception.image_dedup import BrainImageChangeFilter, FrameChangeDecision
from main_agent.perception.person_events import PersonEventTracker
from main_agent.perception.packager import build_visual_frame
from main_agent.perception.rate_controller import PerceptionRateController
from main_agent.perception.search_frames import SearchFrameStore
from main_agent.perception.visual_sampling import LatestVisualFrames
from utils.error_capture import capture_agent_error
from utils.observer import NoOpTraceObserver, TraceObserver, emit_event
from utils.telemetry import get_monitor

logger = logging.getLogger(__name__)

_VISUAL_REFRESH_INTERVAL_SEC = 1.0


class PerceptionPlane:
    """Unified capture-to-Brain plane.

    The plane routes references, applies sampling policy, and packages the
    stable BrainInput protocol. ASR and face detection are optional built-ins;
    neither owns the other modality's lifecycle.
    """

    def __init__(
        self,
        event_q: asyncio.Queue,
        *,
        capture_ports: Iterable[CapturePort],
        embodiment_id: str,
        face_processor: FaceProcessor | None = None,
        observer: TraceObserver | None = None,
        asr_enabled: bool | None = None,
        asr_config: AsrConfig | None = None,
        rate_controller: PerceptionRateController | None = None,
        on_asr_signal: Any | None = None,
        visual_frame_sink: Any | None = None,
        audio_sample_sink: Any | None = None,
        visual_ingress_tracker: Any | None = None,
        input_metadata: dict[str, Any] | None = None,
        brain_session_id: str | None = None,
    ) -> None:
        self._event_q = event_q
        self._brain_inputs_dropped = 0
        self._embodiment_id = str(embodiment_id or "unknown")
        self._capture_ports = tuple(capture_ports)
        if not self._capture_ports:
            raise ValueError("PerceptionPlane requires at least one capture port")
        self._observer = observer or NoOpTraceObserver()
        self._rate_controller = rate_controller or PerceptionRateController()
        self._face_processor = face_processor or FaceProcessor(observer=self._observer)
        self._on_asr_signal = on_asr_signal
        self._visual_frame_sink = visual_frame_sink
        self._audio_sample_sink = audio_sample_sink
        self._visual_ingress_tracker = visual_ingress_tracker
        self._input_metadata = dict(input_metadata or {})
        self._brain_session_id = brain_session_id
        perception_config = load_perception_config()
        self._brain_image_config = perception_config.brain_image
        self._brain_image_change_filter = BrainImageChangeFilter(
            self._brain_image_config.dedup
        )
        self._person_events = PersonEventTracker()
        self._audio_intents = AudioIntentDetector()
        asr_config = asr_config or perception_config.asr
        gate_config = perception_config.gate
        self._gate = PerceptionGatePipeline(
            quality_enabled=gate_config.quality.enabled,
            min_voiced_ms=gate_config.quality.min_voiced_ms,
            priority_window_margin_ms=gate_config.priority.window_margin_ms,
            user_speech_type=gate_config.priority.user_speech_type,
        )
        # A priority capture drains for at most this capped window once an
        # open utterance (speech_start) has been registered but its final has
        # not yet arrived.  If speech_start hasn't arrived by the time the
        # user releases, the utterance is considered not-yet-started and is
        # not waited for.
        self._priority_speech_drain_timeout_sec = min(
            max(gate_config.priority.final_timeout_ms, 200) / 1000.0,
            0.8,
        )
        self._priority_speech_tasks: dict[str, asyncio.Task[Any]] = {}
        self._asr = AsrProcessor(
            on_signal=self._accept_asr_signal,
            on_health_changed=self._accept_asr_health,
            observer=self._observer,
            config=asr_config,
            enabled=asr_enabled,
        )
        # Provider reconnects can re-deliver already-published finals in one
        # burst; replays and stale finals are dropped before the gate queue.
        self._final_dedup = AsrFinalDedup(asr_config.final_dedup)
        self._asr_open_windows: dict[str, tuple[int, int]] = {}
        self._brain_image_enabled = _env_bool(
            "STREAMING_VLM_ENABLED",
            _env_bool("CONTINUOUS_VLM_ENABLED", True),
        )
        self._latest_state: dict[str, str | None] = {}
        self.search_frames = SearchFrameStore()
        self._image_tasks: set[asyncio.Task[Any]] = set()
        self._sample_interval = min(
            1.0 / self._rate_controller.fps("brain.image"), _VISUAL_REFRESH_INTERVAL_SEC,
        )
        self._visual_samples = LatestVisualFrames(
            max_age_sec=self._sample_interval + 0.5, on_discard=self._discard_visual_sample,
        )
        self._next_sample_at = 0.0
        self._next_visual_refresh_at = 0.0
        self._pending_visual_change = None
        self._visual_change_task = None
        self._pending_face_notice = None
        self._face_notice_task = None
        self._visual_ingress_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="visual-ingress")
        self._sample_task: asyncio.Task[None] | None = None
        self._face_annotation_at: dict[str, float] = {}
        self._face_processor.set_completion_callback(
            self._accept_completed_face_frame
        )
        self._capture_workers: list[dict[str, Any]] = [
            {
                "port_index": index,
                "state": "stopped",
                "task_alive": False,
                "event_count": 0,
                "last_event_at_ms": 0,
                "last_error_at_ms": 0,
                "last_error": "",
                "restart_count": 0,
                "recovered_count": 0,
                "consecutive_errors": 0,
                "last_recorded_error_at_ms": 0,
            }
            for index, _port in enumerate(self._capture_ports)
        ]
        self._closed = False

    @property
    def face_processor(self) -> FaceProcessor:
        return self._face_processor

    @property
    def vad_threshold(self) -> float:
        return self._asr.vad_threshold

    def set_vad_threshold(self, threshold: float) -> None:
        self._asr.set_vad_threshold(threshold)

    def set_asr_enabled(self, enabled: bool) -> None:
        self._asr.set_enabled(enabled)

    async def abort_speech(self, *, session_id: str, reason: str) -> None:
        """Close input activity even if the ASR provider lost its final event."""
        emitted = await self._asr.abort_active(reason, session_id=session_id)
        if emitted:
            return
        now_ms = int(time.time() * 1000)
        await self._accept_asr_signal(AsrSignal(
            kind="speech_aborted",
            session_id=session_id or "default",
            timestamp_ms=now_ms,
            start_timestamp_ms=now_ms,
            end_timestamp_ms=now_ms,
            metadata={"reason": reason},
        ))

    async def finalize_speech(self, *, session_id: str, reason: str) -> None:
        """Finish the current utterance after all preceding PCM is consumed."""
        await self._asr.finalize_active(reason, session_id=session_id)

    async def drain(self) -> None:
        """Wait for scheduled visual processing without closing Perception."""

        while True:
            await self._face_processor.drain()
            tasks = tuple(task for task in self._image_tasks if not task.done())
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
                continue
            # Face callbacks can enqueue image work while drain is yielding.
            await asyncio.sleep(0)
            if not self._image_tasks:
                return

    async def run(self) -> None:
        print(
            f"[perception_plane] capture_ports={len(self._capture_ports)} "
            f"asr_enabled={self._asr.enabled}",
            flush=True,
        )
        asr_task = asyncio.create_task(self._supervise_asr(), name="perception-asr")
        capture_tasks = [
            asyncio.create_task(
                self._supervise_port(index, port),
                name=f"perception-capture-{index}",
            )
            for index, port in enumerate(self._capture_ports)
        ]
        try:
            await asyncio.gather(*capture_tasks)
        finally:
            self._asr.close()
            await asyncio.gather(asr_task, return_exceptions=True)
            if self._image_tasks:
                await asyncio.gather(*tuple(self._image_tasks), return_exceptions=True)
            await self._face_processor.close()
            self._offer_brain_input(None)

    async def _supervise_asr(self) -> None:
        while not self._closed:
            try:
                await self._asr.run()
                if self._asr._closing or self._asr._closed:
                    return
                raise RuntimeError("ASR worker exited unexpectedly")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._closed or self._asr._closing:
                    return
                emit_event("perception", "asr_worker_restarting", {
                    "error": str(exc), "backoff_sec": 1.0,
                }, observer=self._observer)
                await asyncio.sleep(1.0)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._person_events.clear()
        self._visual_samples.clear()
        self._pending_visual_change = None
        self._pending_face_notice = None
        if self._face_notice_task is not None:
            self._face_notice_task.cancel()
        if self._visual_change_task is not None:
            self._visual_change_task.cancel()
        if self._sample_task is not None:
            self._sample_task.cancel()
        self._visual_ingress_executor.shutdown(wait=False, cancel_futures=True)
        if self._visual_ingress_tracker is not None:
            self._visual_ingress_tracker.finish_pending(reason="perception_closed")
        self.search_frames.close()
        for task in self._priority_speech_tasks.values():
            task.cancel()
        self._priority_speech_tasks.clear()
        for port in self._capture_ports:
            close = getattr(port, "close", None)
            if callable(close):
                close()
        self._asr.close()

    async def handle_priority_speech(
        self,
        *,
        action: str,
        capture_id: str,
        session_id: str,
        timestamp_ms: int,
        expect_final: bool = True,
    ) -> None:
        """Route browser priority-speech control through the perception gate."""
        session_id = str(session_id or "water-ui")
        capture_id = str(capture_id or "").strip()
        if not capture_id:
            return
        existing = self._priority_speech_tasks.pop(session_id, None)
        if existing is not None:
            existing.cancel()
        if action == "start":
            decision = self._gate.begin_priority_speech(
                session_id=session_id,
                capture_id=capture_id,
                timestamp_ms=timestamp_ms,
            )
        elif action == "end":
            decision = self._gate.end_priority_speech(
                session_id=session_id,
                capture_id=capture_id,
                timestamp_ms=timestamp_ms,
            )
            # Only await a final that has already registered a speech_start.
            # If speech_start hasn't arrived by release time the utterance is
            # not yet in the ASR pipeline and is intentionally ignored.
            # expect_final from the browser is advisory — it does not create a
            # wait on its own.
            if self._gate.priority.awaiting_final(session_id):
                delay_sec = self._priority_speech_drain_timeout_sec  # ≤0.8 s
            else:
                delay_sec = 0.0
            self._schedule_priority_speech_commit(
                session_id=session_id,
                capture_id=capture_id,
                delay_sec=delay_sec,
            )
        else:
            return
        await self._emit_brain_input(
            trigger="manual",
            session_id=session_id,
            timestamp_ms=timestamp_ms,
            state=self._latest_state.get(session_id),
            metadata={
                **decision.as_metadata(),
                "activity_kind": f"priority_speech_{action}",
                "context_visible": False,
            },
            apply_gate=False,
        )

    def _schedule_priority_speech_commit(
        self,
        *,
        session_id: str,
        capture_id: str,
        delay_sec: float,
    ) -> None:
        existing = self._priority_speech_tasks.pop(session_id, None)
        if existing is not None and existing is not asyncio.current_task():
            existing.cancel()
        task = asyncio.create_task(
            self._commit_priority_speech_after(
                session_id=session_id,
                capture_id=capture_id,
                delay_sec=delay_sec,
            ),
            name=f"priority-speech-commit-{capture_id}",
        )
        self._priority_speech_tasks[session_id] = task

    async def _commit_priority_speech_after(
        self,
        *,
        session_id: str,
        capture_id: str,
        delay_sec: float,
    ) -> None:
        try:
            await asyncio.sleep(max(0.0, delay_sec))
            decision, combined_signal = self._gate.priority.commit_priority_speech(
                session_id=session_id,
                capture_id=capture_id,
            )
            if combined_signal is not None:
                await self._publish_asr_signal(combined_signal)
            await self._emit_brain_input(
                trigger="manual",
                session_id=session_id,
                timestamp_ms=int(time.time() * 1000),
                state=self._latest_state.get(session_id),
                metadata={
                    **decision.as_metadata(),
                    "activity_kind": "priority_speech_release",
                    "context_visible": False,
                },
                apply_gate=False,
            )
        except asyncio.CancelledError:
            return
        finally:
            current = self._priority_speech_tasks.get(session_id)
            if current is asyncio.current_task():
                self._priority_speech_tasks.pop(session_id, None)

    def snapshot(self) -> dict[str, Any]:
        return {
            "asr_enabled": self._asr.enabled,
            "asr": self._asr.snapshot(),
            "rate_controller": self._rate_controller.snapshot(),
            "state": dict(self._latest_state),
            "capture_workers": [
                {
                    key: value
                    for key, value in worker.items()
                    if key != "last_recorded_error_at_ms"
                }
                for worker in self._capture_workers
            ],
            "capture_ports": [
                port.snapshot() if callable(getattr(port, "snapshot", None)) else {}
                for port in self._capture_ports
            ],
        }

    async def _supervise_port(self, index: int, port: CapturePort) -> None:
        worker_state = self._capture_workers[index]
        backoff_sec = 0.2
        while not self._closed:
            recovered = worker_state["restart_count"] > worker_state["recovered_count"]
            recovery_event_baseline = int(worker_state["event_count"])
            worker_state["state"] = "starting"
            worker_state["task_alive"] = True
            worker = asyncio.create_task(
                self._pump_port(index, port),
                name=f"perception-capture-worker-{index}",
            )
            emit_event(
                "perception",
                "capture_port_started",
                {
                    "port_index": index,
                    "restart_count": worker_state["restart_count"],
                    "port": self._port_identity(port),
                },
                observer=self._observer,
            )
            try:
                while not self._closed:
                    done, _pending = await asyncio.wait({worker}, timeout=1.0)
                    if done:
                        await worker
                        worker_state["state"] = "stopped"
                        worker_state["task_alive"] = False
                        return
                    worker_state["state"] = "running"
                    if (
                        recovered
                        and int(worker_state["event_count"]) > recovery_event_baseline
                    ):
                        worker_state["recovered_count"] = worker_state["restart_count"]
                        worker_state["consecutive_errors"] = 0
                        recovered = False
                        backoff_sec = 0.2
                        emit_event(
                            "perception",
                            "capture_port_recovered",
                            {
                                "port_index": index,
                                "restart_count": worker_state["restart_count"],
                                "port": self._port_identity(port),
                            },
                            observer=self._observer,
                        )
            except asyncio.CancelledError:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
                raise
            except Exception as exc:
                worker_state["task_alive"] = False
                if self._closed:
                    return
                message = str(exc) or type(exc).__name__
                worker_state["state"] = "backoff"
                worker_state["last_error"] = message
                worker_state["last_error_at_ms"] = int(time.time() * 1000)
                worker_state["restart_count"] += 1
                worker_state["consecutive_errors"] += 1
                emit_event(
                    "perception",
                    "capture_port_error",
                    {
                        "port_index": index,
                        "error": message,
                        "restart_count": worker_state["restart_count"],
                        "port": self._port_identity(port),
                    },
                    observer=self._observer,
                )
                self._record_capture_error(index, port, exc=exc, message=message)
                emit_event(
                    "perception",
                    "capture_port_restarting",
                    {
                        "port_index": index,
                        "backoff_sec": backoff_sec,
                        "restart_count": worker_state["restart_count"],
                        "port": self._port_identity(port),
                    },
                    observer=self._observer,
                )
                await asyncio.sleep(backoff_sec)
                backoff_sec = min(2.0, backoff_sec * 2.0)
            finally:
                if not worker.done():
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                worker_state["task_alive"] = False
        worker_state["state"] = "stopped"

    async def _pump_port(self, index: int, port: CapturePort) -> None:
        worker_state = self._capture_workers[index]
        async for event in port.events():
            if self._closed:
                return
            worker_state["state"] = "running"
            worker_state["event_count"] += 1
            worker_state["last_event_at_ms"] = int(time.time() * 1000)
            await self._accept_capture_event(event)

    def _record_capture_error(
        self,
        index: int,
        port: CapturePort,
        *,
        message: str,
        exc: BaseException | None = None,
    ) -> None:
        worker = self._capture_workers[index]
        now_ms = int(time.time() * 1000)
        if now_ms - int(worker["last_recorded_error_at_ms"]) < 30_000:
            return
        worker["last_recorded_error_at_ms"] = now_ms
        capture_agent_error(
            node="perception.capture_port",
            operation="capture",
            component="perception",
            exc=exc,
            message=message,
            impact="capture_degraded",
            extra={
                "port_index": index,
                "restart_count": worker["restart_count"],
                "port": self._port_identity(port),
            },
        )

    @staticmethod
    def _port_identity(port: CapturePort) -> dict[str, Any]:
        snapshot_fn = getattr(port, "snapshot", None)
        try:
            snapshot = snapshot_fn() if callable(snapshot_fn) else {}
        except Exception:
            snapshot = {}
        if not isinstance(snapshot, dict):
            snapshot = {}
        return {
            "kind": str(snapshot.get("kind") or type(port).__name__),
            "source_id": str(snapshot.get("source_id") or ""),
        }

    async def _accept_capture_event(self, event: CaptureEvent) -> None:
        state = self._accept_state(event.session_id, event.state)
        capture_timing = {}
        if event.type == "image" and isinstance(event.payload, dict):
            received = event.payload.get("received_monotonic")
            if isinstance(received, (int, float)) and received > 0:
                capture_timing["capture_queue_ms"] = round(
                    max(0.0, time.perf_counter() - received) * 1000, 2)
        self._observer.emit(
            "perception",
            "capture_event",
            {
                "sdk_id": event.sdk_id,
                "session_id": event.session_id,
                "sequence": event.sequence,
                "source_ts": event.timestamp_ms,
                "type": event.type,
                **capture_timing,
            },
        )
        if event.type == "image":
            self._accept_image(event, state=state)
            return
        if event.type == "audio":
            payload = event.payload if isinstance(event.payload, dict) else {}
            data = payload.get("data") if isinstance(payload, dict) else event.payload
            if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
                logger.warning(
                    "Perception received empty/invalid audio session=%s sequence=%s "
                    "payload_type=%s payload_keys=%s",
                    event.session_id,
                    event.sequence,
                    type(data).__name__,
                    sorted(payload.keys()) if isinstance(payload, dict) else [],
                )
                return
            sample_rate = int(payload.get("sample_rate") or 16_000)
            if self._audio_sample_sink is not None:
                channels = max(1, int(payload.get("channels") or 1))
                width = max(1, int(payload.get("sample_width") or 2))
                audio = AudioBufferRef((data,), sample_rate=sample_rate, channels=channels,
                    sample_width=width, start_timestamp_ms=event.timestamp_ms,
                    end_timestamp_ms=event.timestamp_ms + int(len(data) * 1000 / (sample_rate * channels * width)))
                ref = f"audio:{event.sdk_id}:{event.session_id}:{event.sequence}"
                sample = BrainInput(input_id=ref, session_id=self._brain_session_id or event.session_id,
                    embodiment_id=self._embodiment_id, timestamp_ms=event.timestamp_ms,
                    trigger="audio", text=None, image=None,
                    audio=MediaValue(ref, event.timestamp_ms, audio),
                    metadata={**self._input_metadata, "capture_source_id": event.sdk_id,
                              "received_timestamp_ms": int(time.time() * 1000)})
                self._audio_sample_sink(sample)
            logger.debug(
                "Perception audio ingress session=%s sequence=%s timestamp_ms=%s "
                "bytes=%s sample_rate=%s",
                event.session_id,
                event.sequence,
                event.timestamp_ms,
                len(data),
                sample_rate,
            )
            if self._gate.priority.should_drop_audio(
                session_id=event.session_id,
                timestamp_ms=event.timestamp_ms,
            ):
                self._observer.emit(
                    "perception",
                    "priority_speech_tail_audio_dropped",
                    {
                        "session_id": event.session_id,
                        "source_ts": event.timestamp_ms,
                    },
                )
                logger.warning(
                    "Perception dropped audio after priority speech release "
                    "session=%s timestamp_ms=%s bytes=%s",
                    event.session_id,
                    event.timestamp_ms,
                    len(data),
                )
                return
            await self._asr.submit(
                session_id=event.session_id,
                timestamp_ms=event.timestamp_ms,
                data=data,
                sample_rate=sample_rate,
                metadata=event.metadata,
            )
            return
        if event.type == "control":
            payload = event.payload if isinstance(event.payload, dict) else {}
            if payload.get("kind") == "microphone_status" and str(
                payload.get("state") or ""
            ) in {"muted", "stopped", "error"}:
                await self.finalize_speech(
                    session_id=event.session_id,
                    reason=f"microphone_{payload.get('state')}",
                )
                return
            if payload.get("kind") == "body_anomaly":
                # Device fault detected at the capture (e.g. nav stuck): enter
                # as a system-origin input with stop_intent so the existing
                # stop fast path fires — cancel, device stop, fixed ack — with
                # no gate round and no model call.
                await self._emit_brain_input(
                    trigger="manual",
                    session_id=event.session_id,
                    timestamp_ms=event.timestamp_ms,
                    state=state,
                    text=MediaValue(
                        id=f"anomaly_{event.sdk_id}_{event.sequence}",
                        timestamp_ms=event.timestamp_ms,
                        value=str(payload.get("text") or "设备异常"),
                        metadata={"source": "body_state"},
                    ),
                    metadata={
                        "stop_intent": True,
                        "anomaly_fast_path": True,
                        "anomaly_reason": str(payload.get("reason") or ""),
                        "stop_ack_text": str(payload.get("ack_text") or ""),
                        "system_origin": True,
                    },
                    apply_gate=False,
                )
                return
            return
        if event.type == "text":
            payload = event.payload if isinstance(event.payload, dict) else {}
            text = str(payload.get("text") or "").strip()
            if text:
                # Client-side ASR finals enter CapturePort as ``text`` events
                # (``submit_text``), bypassing AsrProcessor.  Apply the same
                # replay guard as server-side ASR before one retransmitted
                # final can execute a command twice.  Use receipt time as the
                # end clock: client source timestamps may be skewed, but the
                # source timestamp still provides a stable utterance id.
                received_ms = int(time.time() * 1000)
                # Explicit input identities distinguish repeated submissions;
                # content replay detection remains the default for live ASR.
                replay = None if event.metadata.get("text_deduplication") == "input_id" else self._final_dedup.is_replay(AsrSignal(
                    kind="speech_final",
                    session_id=event.session_id,
                    timestamp_ms=received_ms,
                    start_timestamp_ms=int(event.timestamp_ms or received_ms),
                    end_timestamp_ms=received_ms,
                    text=text,
                    metadata={"provider_final_timestamp_ms": received_ms},
                ))
                if replay is not None:
                    self._observer.emit(
                        "perception",
                        "asr_duplicate_dropped",
                        {**replay, "source": str(payload.get("source") or "sdk")},
                    )
                    return
                await self._emit_brain_input(
                    trigger="text",
                    session_id=event.session_id,
                    timestamp_ms=event.timestamp_ms,
                    state=state,
                    text=MediaValue(
                        id=f"text_{event.sdk_id}_{event.sequence}",
                        timestamp_ms=event.timestamp_ms,
                        value=text,
                        metadata={"source": str(payload.get("source") or "sdk")},
                    ),
                    metadata=self._gate.classify_event(
                        source_role="user",
                        event_kind="text",
                        timestamp_ms=event.timestamp_ms,
                    ).as_metadata()
                    | dict(event.metadata),
                    apply_gate=False,
                )
            return

    def _accept_image(self, event: CaptureEvent, *, state: str | None) -> None:
        source_id = f"{event.sdk_id}:{event.session_id}"
        frame = frame_ref_from_capture(
            event.payload,
            session_id=event.session_id,
            source_id=source_id,
            timestamp_ms=event.timestamp_ms,
            metadata=event.metadata,
        )
        if frame is None:
            self._observer.emit(
                "perception",
                "image_dispatch_completed",
                {
                    "session_id": event.session_id,
                    "sequence": event.sequence,
                    "source_ts": event.timestamp_ms,
                    "brain_published": False,
                    "reason": "invalid_frame",
                },
            )
            return

        frame.metadata.setdefault("received_timestamp_ms", int(time.time() * 1000))
        self.search_frames.offer(frame)
        self._offer_visual_sample(frame)
        run_face = self._rate_controller.allow(
            "face.detect",
            event.timestamp_ms,
            source_id=source_id,
        )
        if not run_face:
            self._observer.emit(
                "perception",
                "image_dispatch_completed",
                {
                    "session_id": event.session_id,
                    "sequence": event.sequence,
                    "source_ts": event.timestamp_ms,
                    "brain_published": False,
                    "reason": "rate_limited",
                },
            )
            return
        del state
        self._start_visual_ingress(frame)
        frame.metadata["visual_ingress_stage"] = "face"
        try:
            face_task = self._face_processor.schedule(frame)
        except BaseException:
            self._finish_visual_ingress(frame, "failed", "face_schedule_failed")
            raise
        if face_task is None:
            self._finish_visual_ingress(frame, "discarded", "face_busy")
        else:
            def face_finished(task):
                if task.cancelled():
                    self._finish_visual_ingress(frame, "discarded", "face_cancelled")
                elif task.exception() is not None:
                    self._finish_visual_ingress(frame, "failed", "face_processing_failed")
                elif (frame.metadata.get("visual_ingress_stage") == "face"
                      and not callable(getattr(getattr(self._face_processor, "_client", None), "offer_frame", None))):
                    self._finish_visual_ingress(frame, "failed", "face_no_completion")
            face_task.add_done_callback(face_finished)
        self._observer.emit(
            "perception",
            "image_dispatch_completed",
            {
                "session_id": event.session_id,
                "sequence": event.sequence,
                "source_ts": event.timestamp_ms,
                "brain_published": False,
                "reason": (
                    "face_queued" if face_task is not None else "face_busy"
                ),
            },
        )

    def _start_visual_ingress(self, frame: ImageFrameRef) -> None:
        capture_id = str(frame.metadata.get("capture_id") or "capture_" + uuid4().hex)
        source_id = str(frame.metadata.get("capture_source_id") or frame.source_id or frame.session_id)
        frame.metadata.update(capture_id=capture_id, capture_source_id=source_id)
        if self._visual_ingress_tracker is not None:
            self._visual_ingress_tracker.start(capture_id, source_id=source_id,
                                               session_id="default", timestamp_ms=frame.timestamp_ms)

    def _offer_visual_sample(self, frame: ImageFrameRef) -> None:
        if self._closed or not self._brain_image_enabled:
            return
        self._visual_samples.offer(frame)
        self._ensure_sample_task()

    def _discard_visual_sample(self, frame: ImageFrameRef) -> None:
        # An unresolved Face request may still make this capture a candidate.
        if frame.metadata.get("visual_ingress_stage") != "face":
            self._finish_visual_ingress(frame, "discarded", "brain_rate_limited")

    def _ensure_sample_task(self) -> None:
        if self._sample_task is None or self._sample_task.done():
            self._sample_task = asyncio.create_task(self._sample_latest_frames(), name="perception-visual-samples")
            self._track_image_task(self._sample_task)

    async def _sample_latest_frames(self) -> None:
        try:
            # Observe one empty tick before stopping, so a source at the same
            # FPS is not penalized for arriving just after a sampling tick.
            while not self._closed:
                now = time.monotonic()
                if not self._next_sample_at:
                    self._next_sample_at = now
                elif self._next_sample_at < now:
                    # A source resuming after idle must not replay an old tick.
                    self._next_sample_at += (int((now - self._next_sample_at) / self._sample_interval) + 1) * self._sample_interval
                await asyncio.sleep(max(0.0, self._next_sample_at - now))
                now = time.monotonic()
                sample_tick = self._next_sample_at
                missed = max(0, int((now - self._next_sample_at) / self._sample_interval))
                self._next_sample_at += (missed + 1) * self._sample_interval
                if missed:
                    continue
                selected = self._visual_samples.take(time.perf_counter())
                if selected is not None:
                    frame, annotation = selected
                    try:
                        await self._publish_annotated_image(frame, annotation, emit_event=False)
                        if frame.metadata.get("visual_sample_published"):
                            self._finish_visual_ingress(frame, "published")
                        else:
                            self._finish_visual_ingress(frame, "failed", "visual_frame_unavailable")
                            continue
                        # Use the sampling schedule, not packaging completion time:
                        # small latency changes must not turn a 1 Hz refresh into 0.5 Hz.
                        refresh_due = sample_tick + 1e-9 >= self._next_visual_refresh_at
                        pending = self._pending_visual_change
                        frame.metadata["_visual_refresh_due"] = refresh_due or bool(
                            pending and pending[0].metadata.get("_visual_refresh_due")
                        )
                        if refresh_due:
                            self._next_visual_refresh_at = sample_tick + _VISUAL_REFRESH_INTERVAL_SEC
                        self._pending_visual_change = frame, annotation
                        if self._visual_change_task is None or self._visual_change_task.done():
                            self._visual_change_task = asyncio.create_task(self._detect_visual_changes(), name="perception-visual-changes")
                            self._track_image_task(self._visual_change_task)
                    except asyncio.CancelledError:
                        self._finish_visual_ingress(frame, "discarded", "publish_cancelled")
                        raise
                    except Exception:
                        self._finish_visual_ingress(frame, "failed", "publish_failed")
                        logger.exception("Visual sample packaging failed")
                else:
                    break
                # Skip missed ticks after a slow sink; never release a catch-up burst.
                now = time.monotonic()
                if self._next_sample_at <= now:
                    self._next_sample_at += (int((now - self._next_sample_at) / self._sample_interval) + 1) * self._sample_interval
                # A fractional FPS (e.g. 1.5) must also land on the 1s refresh
                # deadline instead of waiting for its next ordinary sample tick.
                if self._next_visual_refresh_at > now:
                    self._next_sample_at = min(self._next_sample_at, self._next_visual_refresh_at)
        finally:
            if self._sample_task is asyncio.current_task():
                self._sample_task = None

    async def _detect_visual_changes(self) -> None:
        while not self._closed and self._pending_visual_change is not None:
            frame, annotation = self._pending_visual_change
            self._pending_visual_change = None
            try:
                def detect():
                    return self._brain_image_change_filter.evaluate(
                        frame.ndarray(), source_key=frame.source_id or frame.session_id,
                        timestamp_ms=frame.timestamp_ms, annotation=annotation,
                    )
                change = await asyncio.to_thread(detect)
                refresh_due = bool(frame.metadata.get("_visual_refresh_due"))
                if refresh_due and not change.publish:
                    change = replace(change, publish=True, reason="periodic_refresh")
                await self._emit_visual_event(frame, change, periodic_refresh=refresh_due)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Visual change detection failed")

    @staticmethod
    def _visual_metadata(frame: ImageFrameRef) -> dict[str, Any]:
        return {key: value for key, value in frame.metadata.items() if not key.startswith("_visual_")}

    async def _publish_person_presence(self, frame: ImageFrameRef, presence: dict[str, Any]) -> None:
        """Refresh current people without packaging pixels or waking a decision."""
        update = BrainInput(input_id=f"people_{uuid4().hex[:12]}",
            session_id=self._brain_session_id or "default", embodiment_id=self._embodiment_id,
            timestamp_ms=frame.timestamp_ms, trigger="frame", text=None, audio=None, image=None,
            metadata={"person_presence_update": True, "person_presence": presence,
                      "received_timestamp_ms": int(time.time() * 1000),
                      "decision_eligible": False, "retention": "turn"})
        if self._visual_frame_sink is not None:
            value = self._visual_frame_sink(update)
            if hasattr(value, "__await__"):
                await value
        else:
            self._offer_brain_input(update)

    async def _emit_visual_event(
        self, frame: ImageFrameRef, change: Any, visual_event_id: str = "", *,
        image: MediaValue | None = None, periodic_refresh: bool = False,
    ) -> bool:
        if self._closed or not getattr(change, "publish", False):
            return False
        reason = str(getattr(change, "reason", "") or "")
        semantic = bool(visual_event_id) or reason == "face_appeared" or reason.startswith("visual_event:")
        if not semantic and not self._brain_image_enabled:
            return False
        if not semantic and not self._rate_controller.allow_event("brain.image", force=periodic_refresh):
            frame.metadata["visual_trigger_rate_limited"] = True
            return False
        capture_id = str(frame.metadata.setdefault("capture_id", "capture_" + uuid4().hex))
        metadata = self._visual_metadata(frame)
        if image is not None:
            metadata = deepcopy(metadata)
        await self._emit_brain_input(trigger="frame", session_id=frame.session_id,
            timestamp_ms=frame.timestamp_ms, state=self._latest_state.get(frame.session_id), image=image,
            metadata={**metadata, "capture_id": capture_id,
                **({"event_frame_id": image.id} if image is not None else {}),
                "received_timestamp_ms": int(time.time() * 1000),
                "capture_source_id": str(frame.metadata.get("capture_source_id") or frame.source_id or frame.session_id),
                "run_id": get_monitor().run_id, "decision_eligible": True,
                "anchor_timestamp_ms": frame.timestamp_ms,
                "anchor_frame_id": image.id if image is not None else str(frame.metadata.get("anchor_frame_id") or ""),
                "frame_change_reason": reason,
                "visual_content_changed": getattr(change, "visual_content_changed", None),
                "visual_event_id": visual_event_id, "visual_trigger_emitted_at": time.monotonic()})
        return True

    def _finish_visual_ingress(self, frame: ImageFrameRef, status: str, reason: str = "") -> None:
        frame.metadata["visual_ingress_stage"] = "finished"
        if self._visual_ingress_tracker is not None:
            self._visual_ingress_tracker.finish(str(frame.metadata.get("capture_id") or ""),
                source_id=str(frame.metadata.get("capture_source_id") or frame.source_id or frame.session_id),
                status=status, reason=reason)

    async def _accept_completed_face_frame(
        self,
        frame: ImageFrameRef,
        annotation: dict[str, Any],
    ) -> None:
        if self._closed:
            self._finish_visual_ingress(frame, "discarded", "perception_closed")
            return
        frame.metadata["_visual_annotation"] = annotation
        self.search_frames.complete(frame, annotation)
        try:
            await self._process_completed_face_frame(frame, annotation)
        except asyncio.CancelledError:
            self._finish_visual_ingress(frame, "discarded", "selection_cancelled")
            raise
        except Exception:
            self._finish_visual_ingress(frame, "failed", "selection_failed")
            raise

    async def _process_completed_face_frame(
        self, frame: ImageFrameRef, annotation: dict[str, Any],
    ) -> None:
        frame.metadata["visual_ingress_stage"] = "selection"
        if self._brain_image_enabled and self._visual_samples.complete(frame, annotation):
            self._ensure_sample_task()
        elif self._visual_samples.raw is not frame:
            self._finish_visual_ingress(frame, "discarded", "brain_rate_limited")
        source_key = frame.source_id or frame.session_id or "default"
        # Presence advances monotonically, while a valid earlier capture may
        # still beat an unavailable newer capture at the next sampling tick.
        if frame.received_monotonic < self._face_annotation_at.get(source_key, float("-inf")):
            return
        self._face_annotation_at[source_key] = frame.received_monotonic
        # Every valid result advances the tracker before state coalescing.
        # Semantic events use the existing put_nowait lane, never a slow sink.
        person_events, presence, ended = self._person_events.observe(source_key, frame.timestamp_ms, annotation)
        if presence:
            frame.metadata["person_presence"] = presence
        await self._emit_person_events(frame, person_events)
        for encounter_id in ended:
            self._observer.emit("perception", "person_presence_ended", {
                "source_id": source_key, "encounter_id": encounter_id, "source_ts": frame.timestamp_ms})
        if presence:
            self._pending_face_notice = frame, presence
            if self._face_notice_task is None or self._face_notice_task.done():
                self._face_notice_task = asyncio.create_task(self._notify_completed_faces(), name="perception-person-presence")
                self._track_image_task(self._face_notice_task)

    async def _notify_completed_faces(self) -> None:
        """Coalesce current presence only; semantic events are already queued."""
        while not self._closed and self._pending_face_notice is not None:
            frame, presence = self._pending_face_notice
            self._pending_face_notice = None
            try:
                await self._publish_person_presence(frame, presence)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Face notification failed")

    async def _emit_person_events(self, frame: ImageFrameRef, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        # Face input prepared the JPEG URL, dimensions and digest off-loop.
        # Binding a result now only copies annotation metadata; no pixel work.
        visual = build_visual_frame(frame, annotation=frame.metadata.get("_visual_annotation"),
                                    image_config=self._brain_image_config)
        if visual is None:
            raise ValueError("Person event has no valid capture image")
        capture_id = str(frame.metadata.setdefault("capture_id", "capture_" + uuid4().hex))
        annotation_id = hashlib.sha256(json.dumps({
            "face_status": visual.face_status, "faces": [face.model_dump(mode="json") for face in visual.faces],
        }, sort_keys=True).encode("utf-8")).hexdigest()
        image = MediaValue(id=f"{capture_id}:annotation:{annotation_id}", timestamp_ms=frame.timestamp_ms,
            value={**visual.model_dump(mode="python"), "parent_capture_id": capture_id},
            metadata={"capture_id": capture_id, "annotation_id": annotation_id})
        # One person's same-capture stages are already folded by the tracker.
        for event in events:
            original = frame.metadata.get("person_events")
            frame.metadata["person_events"] = [event]
            try:
                await self._emit_visual_event(frame, FrameChangeDecision(True, event["type"], 0.0), event["id"], image=image)
            finally:
                if original is None:
                    frame.metadata.pop("person_events", None)
                else:
                    frame.metadata["person_events"] = original

    async def _publish_annotated_image(
        self,
        frame: ImageFrameRef,
        annotation: dict[str, Any],
        *,
        change: Any | None = None,
        visual_event_id: str = "",
        emit_event: bool = True,
    ) -> None:
        if self._closed:
            return
        face_status = str(annotation.get("face_status") or "fresh")
        visual_frame = await asyncio.get_running_loop().run_in_executor(
            self._visual_ingress_executor,
            partial(build_visual_frame, frame, annotation=annotation, image_config=self._brain_image_config),
        )
        if visual_frame is None:
            return
        capture_id = str(frame.metadata.get("capture_id") or "")
        if not capture_id:
            capture_id = "capture_" + uuid4().hex
            frame.metadata["capture_id"] = capture_id
        capture_source = str(frame.metadata.get("capture_source_id") or frame.source_id or frame.session_id)
        frame_id = capture_id
        frame.metadata["anchor_frame_id"] = frame_id
        image = MediaValue(
            id=frame_id,
            timestamp_ms=frame.timestamp_ms,
            value={**visual_frame.model_dump(mode="python"),
                   "parent_capture_id": capture_id},
            metadata={
                **self._visual_metadata(frame),
                "stage": "processed",
                "face_annotation_match": face_status,
                "face_status": face_status,
                "annotation_age_ms": int(
                    annotation.get("annotation_age_ms") or 0
                ),
                "frame_change_reason": getattr(change, "reason", ""),
                "visual_content_changed": getattr(change, "visual_content_changed", None),
                "visual_event_id": visual_event_id,
                "change_contrast": round(
                    float(getattr(change, "contrast", 0.0) or 0.0), 5
                ),
                "change_global": round(
                    float(getattr(change, "change_ratio", 0.0) or 0.0), 5
                ),
            },
        )
        trigger_metadata = {
            **self._visual_metadata(frame),
            "capture_id": capture_id,
            "capture_source_id": capture_source,
            "run_id": get_monitor().run_id,
            "anchor_timestamp_ms": int(frame.timestamp_ms),
            "anchor_frame_id": frame_id,
            "frame_change_reason": getattr(change, "reason", ""),
            "visual_content_changed": getattr(change, "visual_content_changed", None),
            "visual_event_id": visual_event_id,
            "decision_eligible": False,
        }
        sample = BrainInput(
            input_id=f"frame_{uuid4().hex[:12]}",
            session_id=self._brain_session_id or "default",
            embodiment_id=self._embodiment_id,
            timestamp_ms=int(frame.timestamp_ms),
            trigger="frame", text=None, image=image, audio=None,
            state=self._latest_state.get(frame.session_id),
            metadata=trigger_metadata,
        )
        if self._closed:
            return
        if self._visual_frame_sink is not None:
            value = self._visual_frame_sink(sample)
            if hasattr(value, "__await__"):
                await value
        else:
            self._offer_brain_input(sample)
        frame.metadata["visual_sample_published"] = True
        event_publish = await self._emit_visual_event(frame, change, visual_event_id) if emit_event else False
        self._observer.emit(
            "perception",
            "image_dispatch_completed",
            {
                "session_id": frame.session_id,
                "sequence": 0,
                "source_ts": frame.timestamp_ms,
                "brain_published": event_publish,
                "brain_buffered": self._visual_frame_sink is not None,
                "reason": (
                    "visual_trigger_queued"
                    if event_publish
                    else "visual_trigger_rate_limited" if frame.metadata.get("visual_trigger_rate_limited")
                    else "visual_sample_buffered"
                ),
                "face_status": str(
                    annotation.get("face_status") or "fresh"
                ),
            },
        )

    async def _accept_asr_signal(self, signal: AsrSignal) -> AsrDeliveryReceipt:
        generation = signal.metadata.get("asr_generation")
        start_ts = int(signal.start_timestamp_ms or signal.timestamp_ms or 0)
        opened = self._asr_open_windows.get(signal.session_id)
        matches_open = opened is not None and opened[1] == start_ts
        if generation is not None and generation != self._asr.generation:
            return AsrDeliveryReceipt(reason="old_generation")
        if signal.kind == "speech_start":
            self._asr_open_windows[signal.session_id] = (self._asr.generation, start_ts)
        elif signal.kind == "speech_aborted" and not matches_open:
            return AsrDeliveryReceipt(reason="closed_utterance")
        elif signal.kind == "speech_final" and opened and not matches_open:
            # A late result cannot close a newer canonical listening window.
            return AsrDeliveryReceipt(reason="unmatched_utterance")
        if self._input_metadata:
            signal.metadata.update(self._input_metadata)
        signal_received_timestamp_ms = int(time.time() * 1000)
        provider_final_timestamp_ms = int(
            signal.metadata.get("provider_final_timestamp_ms") or 0
        )
        signal_metadata = dict(signal.metadata)
        signal_metadata.update({
            "asr_signal_received_timestamp_ms": signal_received_timestamp_ms,
            "asr_signal_callback_delay_ms": (
                max(0, signal_received_timestamp_ms - provider_final_timestamp_ms)
                if provider_final_timestamp_ms
                else 0
            ),
        })
        signal = replace(signal, metadata=signal_metadata)
        logger.info(
            "Perception ASR signal kind=%s session=%s timestamp_ms=%s "
            "window=%s-%s text_present=%s audio_bytes=%s metadata_reason=%s",
            signal.kind,
            signal.session_id,
            signal.timestamp_ms,
            signal.start_timestamp_ms,
            signal.end_timestamp_ms,
            bool(str(signal.text or "").strip()),
            signal.audio.byte_length if signal.audio is not None else 0,
            signal.metadata.get("reason") or signal.metadata.get("fallback_reason") or "",
        )
        drop = None
        original_final = signal if signal.kind == "speech_final" else None
        if original_final is not None:
            drop = self._final_dedup.is_replay(signal, remember=False)
            if signal.metadata.get("timestamp_fallback_reason") and drop is None:
                drop = {"reason": "offset_mapping_missing", "utterance_id": f"{signal.session_id}:{start_ts}"}
            if drop is not None:
                self._observer.emit("perception", "asr_duplicate_dropped", drop)
                if not matches_open:
                    return AsrDeliveryReceipt(reason=str(drop["reason"]))
                signal = replace(signal, kind="speech_aborted", text="", audio=None,
                                 metadata={**signal.metadata, "reason": f"asr_final_filtered:{drop['reason']}"})
        signal = self._gate.process_asr(signal)
        if signal.kind == "speech_final":
            signal = replace(
                signal,
                metadata={
                    **signal.metadata,
                    "asr_perception_processing_ms": max(
                        0, int(time.time() * 1000) - signal_received_timestamp_ms
                    ),
                },
            )
        if generation is not None and generation != self._asr.generation:
            return AsrDeliveryReceipt(reason="old_generation")
        # A receipt confirms event submission, not remote browser receipt.
        presented = signal.kind == "audio" or self._emit_asr_presentation_event(signal)
        terminal = signal.kind in {"speech_final", "speech_aborted"}
        if not presented:
            return AsrDeliveryReceipt(reason="presentation_failed", fault=True)
        if terminal and self._asr_open_windows.get(signal.session_id, (None, None))[1] == start_ts:
            self._asr_open_windows.pop(signal.session_id, None)
        if original_final is not None and drop is None:
            self._final_dedup.remember(original_final)
        receipt = AsrDeliveryReceipt(
            accepted=drop is None, terminal_delivered=terminal,
            reason=str(drop["reason"]) if drop else "",
            fault=drop is not None and drop["reason"] in {"stale_final", "offset_mapping_missing"},
        )
        callback = self._on_asr_signal
        if callback is not None:
            try:
                result = callback(signal)
                if asyncio.iscoroutine(result):
                    await asyncio.wait_for(result, timeout=0.5)
            except Exception:
                pass
        if signal.metadata.get("priority_speech_consumed"):
            if (
                signal.kind == "speech_final"
                and self._gate.priority.phase_for(signal.session_id) == "draining"
                and not self._gate.priority.awaiting_final(signal.session_id)
            ):
                self._schedule_priority_speech_commit(
                    session_id=signal.session_id,
                    capture_id=self._gate.priority.capture_id_for(signal.session_id),
                    delay_sec=0.0,
                )
            return receipt
        await self._publish_asr_signal(signal)
        return receipt

    async def _accept_asr_health(self, payload: dict[str, Any]) -> None:
        if payload.get("status") == "retrying":
            # Repair the actually submitted window, even if a queued start was never delivered.
            for session_id, (_, start_ts) in tuple(self._asr_open_windows.items()):
                await self._accept_asr_signal(AsrSignal(
                    kind="speech_aborted", session_id=session_id, timestamp_ms=start_ts,
                    start_timestamp_ms=start_ts, end_timestamp_ms=start_ts,
                    metadata={"asr_generation": self._asr.generation, "reason": "provider_retrying"},
                ))
            return
        if payload.get("status") not in {"failed", "ready", "recognized"}:
            return
        await self._emit_brain_input(
            trigger="manual", session_id="default", timestamp_ms=int(time.time() * 1000),
            metadata={"system_origin": True, "asr_health": dict(payload)},
            apply_gate=False,
        )

    async def _publish_asr_signal(self, signal: AsrSignal) -> None:
        audio_event = self._audio_intents.observe(signal)
        start_ts = int(signal.start_timestamp_ms or signal.timestamp_ms or 0)
        enqueue_timestamp_ms = int(time.time() * 1000)
        provider_final_timestamp_ms = int(
            signal.metadata.get("provider_final_timestamp_ms") or 0
        )
        signal_metadata = {
            "utterance_id": f"{signal.session_id or 'default'}:{start_ts}",
            "asr_brain_queue_depth": self._event_q.qsize(),
            "asr_brain_enqueue_timestamp_ms": enqueue_timestamp_ms,
            "asr_provider_to_brain_enqueue_ms": (
                max(0, enqueue_timestamp_ms - provider_final_timestamp_ms)
                if provider_final_timestamp_ms
                else 0
            ),
            **dict(signal.metadata),
            "speech_start_timestamp_ms": int(signal.start_timestamp_ms or signal.timestamp_ms),
            "speech_end_timestamp_ms": int(signal.end_timestamp_ms or signal.timestamp_ms),
            # Keep the ASR contract's actual utterance range authoritative;
            # Identity uses its end to select only preceding visual evidence.
            "start_timestamp_ms": int(signal.start_timestamp_ms or start_ts),
            "end_timestamp_ms": int(
                signal.end_timestamp_ms or signal.timestamp_ms or 0
            ),
        }
        if audio_event is not None:
            signal_metadata["audio_event"] = audio_event
        if signal.kind == "speech_final":
            emit_event(
                "perception",
                "asr_dispatch_diagnostics",
                {
                    "session_id": signal.session_id,
                    "provider": signal.metadata.get("provider") or "",
                    "speech_end_to_final_ms": signal.metadata.get(
                        "speech_end_to_final_ms", 0
                    ),
                    "asr_signal_callback_delay_ms": signal.metadata.get(
                        "asr_signal_callback_delay_ms", 0
                    ),
                    "asr_perception_processing_ms": signal.metadata.get(
                        "asr_perception_processing_ms", 0
                    ),
                    "asr_provider_to_brain_enqueue_ms": signal_metadata[
                        "asr_provider_to_brain_enqueue_ms"
                    ],
                    "asr_brain_queue_depth": signal_metadata[
                        "asr_brain_queue_depth"
                    ],
                },
                observer=self._observer,
            )
            logger.info(
                "ASR final dispatch provider=%s session=%s final_to_brain_enqueue_ms=%s "
                "perception_processing_ms=%s brain_queue_depth=%s speech_end_to_final_ms=%s",
                signal.metadata.get("provider") or "",
                signal.session_id,
                signal_metadata["asr_provider_to_brain_enqueue_ms"],
                signal_metadata.get("asr_perception_processing_ms", 0),
                signal_metadata["asr_brain_queue_depth"],
                signal.metadata.get("speech_end_to_final_ms", 0),
            )
        text = None
        audio = None
        if signal.text:
            text = MediaValue(
                id=f"asr_{uuid4().hex[:12]}",
                timestamp_ms=signal.timestamp_ms,
                value=signal.text,
                metadata=signal_metadata,
            )
        if signal.audio is not None:
            audio = MediaValue(
                id=f"audio_{uuid4().hex[:12]}",
                timestamp_ms=signal.timestamp_ms,
                value=signal.audio,
                metadata={
                    "sample_rate": signal.audio.sample_rate,
                    "channels": signal.audio.channels,
                    "sample_width": signal.audio.sample_width,
                    "byte_length": signal.audio.byte_length,
                    "start_ts": signal.audio.start_timestamp_ms,
                    "end_ts": signal.audio.end_timestamp_ms,
                    **signal_metadata,
                },
            )
        await self._emit_brain_input(
            trigger=signal.kind,
            session_id=signal.session_id,
            timestamp_ms=signal.timestamp_ms,
            state=self._latest_state.get(signal.session_id),
            text=text,
            audio=audio,
            metadata=signal_metadata,
            apply_gate=False,
        )

    def _emit_asr_presentation_event(self, signal: AsrSignal) -> bool:
        """Mirror ASR lifecycle events to presentation-layer observers."""
        if signal.kind not in {
            "speech_start",
            "speech_partial",
            "speech_stopped",
            "speech_aborted",
            "speech_final",
        }:
            return False

        start_ts = int(signal.start_timestamp_ms or signal.timestamp_ms or 0)
        end_ts = int(signal.end_timestamp_ms or 0)
        session_id = str(signal.session_id or "default")
        phase = {
            "speech_start": "listening",
            "speech_partial": "partial",
            "speech_stopped": "processing",
            "speech_aborted": "aborted",
            "speech_final": "final",
        }[signal.kind]
        speaker_attribution = signal.metadata.get("speaker_attribution")
        payload = {
            "utterance_id": str(signal.metadata.get("utterance_id") or f"{session_id}:{start_ts}"),
            "asr_generation": signal.metadata.get("asr_generation", self._asr.generation),
            "session_id": session_id,
            "phase": phase,
            "transcript": str(signal.text or ""),
            "is_final": signal.kind == "speech_final",
            "start_ts": start_ts,
            "end_ts": end_ts,
            "provider": str(signal.metadata.get("provider") or ""),
            "mode": str(signal.metadata.get("mode") or ""),
            "reason": str(signal.metadata.get("reason") or ""),
            "capture_id": str(signal.metadata.get("capture_id") or ""),
            "scheduling_type": str(signal.metadata.get("scheduling_type") or ""),
            "quality_accepted": signal.metadata.get("quality_accepted"),
            "speaker_id": str(signal.metadata.get("speaker_id") or ""),
            "speaker_label": str(signal.metadata.get("speaker_label") or ""),
            "raw_transcript": str(
                signal.metadata.get("raw_transcript") or signal.text or ""
            ),
            "speaker_attribution": (
                dict(speaker_attribution)
                if isinstance(speaker_attribution, dict)
                else {}
            ),
        }
        if signal.kind == "speech_start":
            event_type = "realtime_speech_started"
        elif signal.kind in {"speech_stopped", "speech_aborted"}:
            event_type = "realtime_speech_stopped"
        else:
            event_type = "realtime_asr_result"
        try:
            self._observer.emit("perception", event_type, payload)
            return True
        except Exception:
            # Presentation telemetry must never affect the perception pipeline.
            return False

    async def _emit_brain_input(
        self,
        *,
        trigger: str,
        session_id: str,
        timestamp_ms: int,
        text: MediaValue | None = None,
        image: MediaValue | None = None,
        audio: MediaValue | None = None,
        state: str | None = None,
        metadata: dict[str, Any] | None = None,
        apply_gate: bool = True,
    ) -> None:
        # Each runtime routes all of its capture sources to one conversation.
        # Legacy in-process callers keep their historical "default" bucket.
        session_id = self._brain_session_id or "default"
        gate_metadata = dict(metadata or {})
        if apply_gate:
            gate_metadata.update(self._gate.classify_event(
                source_role="env" if trigger == "frame" else "user",
                event_kind=trigger,
                timestamp_ms=timestamp_ms,
            ).as_metadata())
        self._offer_brain_input(BrainInput(
            input_id=f"input_{uuid4().hex[:12]}",
            session_id=session_id or "default",
            embodiment_id=self._embodiment_id,
            # Simulation timestamp 0 is a valid replay position. A truthiness
            # fallback replaced only that first frame with wall-clock time,
            # mixing clock domains and repeatedly sealing tiny segments.
            timestamp_ms=int(timestamp_ms),
            trigger=trigger,  # type: ignore[arg-type]
            text=text,
            image=image,
            audio=audio,
            state=state,
            metadata=gate_metadata,
        ))

    def _offer_brain_input(self, item: BrainInput | None) -> None:
        """Enqueue without backpressure; overload sheds the oldest input.

        Blocking here stalls the whole perception plane (ASR signal delivery
        included) whenever the brain consumer falls behind; dropped speech
        content survives in already-delivered partials and the timeline.
        """
        while True:
            try:
                self._event_q.put_nowait(item)
                return
            except asyncio.QueueFull:
                try:
                    self._event_q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                self._brain_inputs_dropped += 1
                if (
                    self._brain_inputs_dropped == 1
                    or self._brain_inputs_dropped % 16 == 0
                ):
                    self._observer.emit(
                        "perception",
                        "brain_event_queue_overflow",
                        {
                            "brain_inputs_dropped": self._brain_inputs_dropped,
                            "queue_limit": self._event_q.maxsize,
                        },
                    )

    def _accept_state(self, session_id: str, state: str | None) -> str | None:
        key = session_id or "default"
        if state is not None:
            self._latest_state[key] = str(state).strip() or None
        return self._latest_state.get(key)

    def _track_image_task(self, task: asyncio.Task[Any]) -> None:
        self._image_tasks.add(task)
        task.add_done_callback(self._image_tasks.discard)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
