# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Embedded Agent boundary. All algorithm construction and ownership live here."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import time
import traceback
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

from .contracts import CaptureEvent
from .contracts.session import (
    SessionCheckpoint, SessionConfig, SessionEvent, SessionFeedback,
    SessionInput, SessionPorts, SessionSettings,
    InputPolicy, SessionPolicy, SessionResources,
)
from .session_profiles import session_allowed_tools, session_prompt
from utils.telemetry import clear_session_monitoring, lifecycle_stage, monitor_enabled, monitor_session, record_event, set_session_monitoring


def load_session_defaults() -> dict:
    """Presentation defaults, without exposing perception/config implementation objects."""
    from .perception import load_perception_config

    perception = load_perception_config()
    return {
        "asr_enabled": perception.asr.enabled,
        "vad_threshold": perception.asr.vad_threshold,
        "source_video_fps": perception.source.video_fps,
        "face_id_fps": perception.rate.face_detection_fps,
        "brain_visual_fps": perception.rate.brain_image_fps,
    }


class _Capture:
    """Queue whole submissions so multipart content cannot interleave with another input."""

    def __init__(self, sid):
        self.source_id = sid
        self.queue = asyncio.Queue(maxsize=256)
        self.sequence = 0
        self.closed = False
        self.closed_event = asyncio.Event()
        self.ack = {}
        self.errors = {}
        self.latest_jpeg = None

    async def submit(self, value: SessionInput):
        if self.closed:
            raise RuntimeError("session input is closed")
        if not value.parts or any(part.kind not in {"text", "image", "audio", "control"} for part in value.parts):
            raise ValueError("input requires supported content parts")
        identifier = value.input_id or uuid4().hex
        if identifier in self.ack:
            raise ValueError("duplicate input_id")
        while len(self.ack) >= 4096:
            oldest = next(iter(self.ack))
            if not self.ack[oldest].is_set():
                raise RuntimeError("too many unacknowledged session inputs")
            self.ack.pop(oldest)
            self.errors.pop(oldest, None)
        self.ack[identifier] = asyncio.Event()
        batch = []
        for part in value.parts:
            self.sequence += 1
            batch.append(CaptureEvent(
                sdk_id=value.source_id, session_id=self.source_id, sequence=self.sequence,
                timestamp_ms=value.timestamp_ms, type=part.kind, payload=part.payload,
                metadata={**value.metadata, "correlation_id": identifier},
            ))
        pending = asyncio.create_task(self.queue.put((identifier, batch)))
        closed = asyncio.create_task(self.closed_event.wait())
        try:
            await asyncio.wait((pending, closed), return_when=asyncio.FIRST_COMPLETED)
            if self.closed:
                raise RuntimeError("session input is closed")
            await pending
        except BaseException:
            self.errors[identifier] = "input submission did not complete"
            self.ack[identifier].set()
            raise
        finally:
            for task in (pending, closed):
                if not task.done():
                    task.cancel()
            await asyncio.gather(pending, closed, return_exceptions=True)
        return identifier

    async def events(self):
        while not self.closed:
            item = await self.queue.get()
            if item is None:
                self.queue.task_done()
                break
            identifier, batch = item
            completed = False
            try:
                for event in batch:
                    if event.type == "image" and isinstance(event.payload, dict) and event.payload.get("encoding") == "jpeg":
                        self.latest_jpeg = event.payload.get("data")
                    yield event
                completed = True
            finally:
                if not completed:
                    self.errors[identifier] = "input processing interrupted"
                self.ack[identifier].set()
                self.queue.task_done()

    def close(self):
        self.closed = True
        self.closed_event.set()
        while not self.queue.empty():
            self.queue.get_nowait()
            self.queue.task_done()
        self.queue.put_nowait(None)
        for identifier, ack in self.ack.items():
            if not ack.is_set():
                self.errors[identifier] = "session closed before processing input"
                ack.set()

    def snapshot(self):
        return {"kind": "session", "queued": self.queue.qsize(), "closed": self.closed}


class _ScopedCapture:
    def __init__(self, port, session_id, normalize_metadata, on_input):
        self._port, self.source_id = port, session_id
        self._normalize_metadata = normalize_metadata
        self._on_input = on_input

    def __getattr__(self, name):
        return getattr(self._port, name)

    async def events(self):
        async for event in self._port.events():
            self._on_input("input", event.type, source_id=event.sdk_id, source_timestamp_ms=event.timestamp_ms)
            yield replace(event, session_id=self.source_id, metadata=self._normalize_metadata(event.metadata))


class _Observer:
    # _observe forwards once to a trace sink or the durable monitor itself.
    mirrors_monitor = True

    def __init__(self, owner):
        self.owner = owner

    def emit(self, component, event_type, payload=None):
        self.owner._observe(component, event_type, dict(payload or {}))


class _Output:
    def __init__(self, owner):
        self.owner = owner

    async def send_text(self, text, metadata=None):
        self.owner._observe("output", "dialogue_text", {**dict(metadata or {}), "text": str(text)})

    async def send_audio(self, audio_b64, metadata):
        self.owner._observe("output", "audio_chunk", {**dict(metadata), "audio_b64": str(audio_b64)})

    def snapshot(self):
        return {"kind": "session"}


class _SmokeLLM:
    provider_name = "session-smoke"
    model = "silent-stub"

    async def chat(self, messages, **kwargs):
        from providers.llm.schemas import LLMResponse, ToolCall
        names = {t["function"]["name"] for t in kwargs.get("tools", [])}
        calls = [ToolCall(id=uuid4().hex, name="silent", arguments={})] if "silent" in names and kwargs.get("tool_choice") != "none" else []
        return LLMResponse(text="", model=self.model, provider=self.provider_name, tool_calls=calls)


class EmbeddedAgentSession:
    """Only public session operations are needed by an embedding host."""

    def __init__(self, config, ports, owner, *, instance_id=None, startup_started=None):
        self.config, self._ports, self._owner = config, ports, owner
        self._instance_id = instance_id or uuid4().hex
        self._monitor_enabled = monitor_enabled(default=config.monitor_enabled)
        self._startup_started = startup_started if startup_started is not None else time.perf_counter()
        self._ready_at = None
        self._first_io = set()
        self._policy = config.policy
        self._admission_lock = asyncio.Lock()
        self._memory = owner._memory
        self._capture = _Capture(config.session_id)
        self._captures = (self._capture,) + tuple(_ScopedCapture(p, config.session_id, self._input_metadata, self._note_first_io) for p in ports.capture_ports)
        self._events = deque(maxlen=20_000)
        self._seq = 0
        self._stream = asyncio.Queue(maxsize=2048)
        self._stream_active = False
        self._stream_failed = asyncio.Event()
        self._agent = self._task = self._tool_dispatcher = self._tts_controller = self._frames = self._llm_client = None
        self._started = asyncio.Event()
        self._closed = self._closing = False
        self._close_lock = asyncio.Lock()
        self._turns = {}
        self._output_id = ""
        self._checkpoint = config.checkpoint

    def _diagnostic(self, name, payload=None):
        if not self._monitor_enabled:
            return
        record_event("agent_session." + name, {
            **(payload or {}), "component": "agent_session", "session_id": self.config.session_id,
            "session_instance_id": self._instance_id,
        })

    def _note_first_io(self, direction, kind, **fields):
        key = (direction, kind)
        if key in self._first_io:
            return
        self._first_io.add(key)
        now = time.perf_counter()
        self._diagnostic("first_" + direction, {"kind": kind, **fields,
            "since_start_ms": round((now - self._startup_started) * 1000, 3),
            "since_ready_ms": round((now - self._ready_at) * 1000, 3) if self._ready_at is not None else None})

    def _emit(self, kind, payload):
        if self._closed:
            return
        self._seq += 1
        event = SessionEvent(self._seq, kind, round(time.time() * 1000), self.config.session_id,
                             dict(payload), str(payload.get("output_id") or ""))
        self._events.append(event)
        if kind in {"session_started", "session_closed", "input_submitted", "policy_changed", "error"}:
            self._diagnostic({"session_started": "started", "session_closed": "closed"}.get(kind, kind),
                             {"seq": event.seq, **payload})
        if kind in {"text", "text_delta", "audio", "audio_end", "tool_event"}:
            self._note_first_io("output", kind, output_id=event.output_id)
        if self._stream_active:
            try:
                self._stream.put_nowait(event)
            except asyncio.QueueFull:
                if not self._stream_failed.is_set():
                    self._diagnostic("output_stream_overflow", {"capacity": self._stream.maxsize,
                        "queue_depth": self._stream.qsize(), "seq": event.seq, "status": "failed"})
                self._stream_failed.set()

    async def _start(self):
        set_session_monitoring(self.config.session_id, self.config.monitor_enabled)
        observer = _Observer(self)
        try:
            with lifecycle_stage('agent.startup.session_imports'):
                from .agent import MainAgent
                from .tools.dispatch import ToolDispatcher
                from .outbound import TTSController
                from .perception.search_frames import LatestSearchVision
                from main_agent.memory.storage.frames import InMemoryFrameStore, create_frame_store_from_env
                from providers.llm import create_brain_client_from_env
                from config import load_control_config
                from utils.observer import observer_context

            with lifecycle_stage('agent.startup.llm'):
                self._llm_client = (_SmokeLLM() if self.config.smoke else create_brain_client_from_env(
                    allow_missing=self.config.allow_missing_model, model_type=self.config.model_type))
            with lifecycle_stage('agent.startup.tts'):
                tts = load_control_config().tts
                self._tts_controller = TTSController.create(
                    enabled=self.config.use_tts, voice=self.config.output_voice or tts.voice, provider_name=tts.provider)
            with lifecycle_stage("agent.startup.tool_dispatch"):
                self._tool_dispatcher = ToolDispatcher(observer=observer)
                self._tool_dispatcher.bindings.register_many(self._ports.tool_bindings or self.config.tool_bindings)
            with lifecycle_stage('agent.startup.frame_store'):
                self._frames = create_frame_store_from_env() if self.config.persistent_frames else InMemoryFrameStore()
            checkpoint = self.config.checkpoint
            if checkpoint is not None and checkpoint.session_id != self.config.session_id:
                raise ValueError("checkpoint belongs to another session")
            with lifecycle_stage('agent.startup.assemble'):
                self._agent = MainAgent(
                    memory_fetcher=self._memory, llm_client=self._llm_client,
                    capture_ports=self._captures, output_port=_Output(self), tool_dispatcher=self._tool_dispatcher, tts_controller=self._tts_controller,
                    observer=observer, session_id=self.config.session_id,
                    state_root=self.config.state_root, frame_store=self._frames,
                    retained_context=checkpoint._context if checkpoint is not None else None,
                    proactive_enabled=self.config.proactive_enabled, use_tts=self.config.use_tts,
                    output_voice=self.config.output_voice, asr_enabled=self.config.asr_enabled,
                    model_type=self.config.model_type, manage_executor=False,
                    capability_prompt=self.config.capability_prompt, device_prompt=self.config.context_prompt,
                    device_id=self.config.capability_profile,
                    interaction_prompt_addendum=session_prompt(self.config.profile),
                    decision_tools_whitelist=(self.config.allowed_tools if self.config.allowed_tools is not None
                                              else session_allowed_tools(self.config.profile)),
                )
            with lifecycle_stage('agent.startup.bind'):
                self._agent.memory.set_write_enabled(self._policy.memory_writes == "read_write")
                self._agent.bind_look_runtime(
                    llm_client=self._llm_client, vision_provider=LatestSearchVision(self._agent.perception.search_frames),
                    progress=self._agent.task_board.note_progress,
                )
                self.configure(SessionSettings(vad_threshold=self.config.vad_threshold))
            with lifecycle_stage('agent.startup.runtime_ready'):
                with observer_context(observer), monitor_session(self.config.session_id):
                    self._task = asyncio.create_task(self._agent.start(), name="agent-session:" + self.config.session_id)
                self._task.add_done_callback(self._runtime_finished)
                ready = asyncio.create_task(self._started.wait())
                try:
                    done, _ = await asyncio.wait((ready, self._task), timeout=30, return_when=asyncio.FIRST_COMPLETED)
                    if self._task in done:
                        self._task.result()
                        raise RuntimeError("agent stopped during startup")
                    if ready not in done:
                        raise TimeoutError("agent session failed to start")
                finally:
                    ready.cancel()
                    await asyncio.gather(ready, return_exceptions=True)
            self._ready_at = time.perf_counter()
            self._emit("session_started", {"duration_ms": round((self._ready_at - self._startup_started) * 1000, 3), "profile": self.config.profile, "memory_backend": self.config.memory_backend,
                "smoke": self.config.smoke, "private_llm_policy_applied": False,
                "provider": getattr(self._llm_client, "provider_name", ""), "model": getattr(self._llm_client, "model", "")})
            return self
        except BaseException:
            try:
                await self.close()
            except BaseException:
                pass
            raise

    def _require_running(self):
        if self._closing or self._closed or self._task is None or self._task.done():
            raise RuntimeError("agent session is not running")

    def _input_metadata(self, metadata, override: InputPolicy | None = None):
        result = dict(metadata)
        for policy in (self._policy.input, override):
            if policy is not None:
                result.update({key: value for key, value in asdict(policy).items() if value is not None})
        return result

    async def submit(self, event: SessionInput):
        if not isinstance(event, SessionInput):
            raise TypeError("submit requires SessionInput")
        admitted_at = time.perf_counter()
        async with self._admission_lock:
            self._require_running()
            event = replace(event, metadata=self._input_metadata(event.metadata, event.policy))
            identifier = await self._capture.submit(event)
            for part in event.parts:
                self._note_first_io("input", part.kind, source_id=event.source_id, source_timestamp_ms=event.timestamp_ms)
            self._emit("input_submitted", {"correlation_id": identifier,
                "kind": event.parts[0].kind, "source_timestamp_ms": event.timestamp_ms,
                "kinds": [part.kind for part in event.parts], "queue_depth": self._capture.queue.qsize(),
                "admission_wait_ms": round((time.perf_counter() - admitted_at) * 1000, 3),
                "question_id": event.metadata.get("question_id", "")})
            return identifier

    async def wait_processed(self, correlation_id, timeout_sec):
        if correlation_id not in self._capture.ack:
            raise KeyError(correlation_id)
        await asyncio.wait_for(self._capture.ack[correlation_id].wait(), timeout_sec)
        if correlation_id in self._capture.errors:
            raise RuntimeError(self._capture.errors[correlation_id])
        self._emit("input_processed", {"correlation_id": correlation_id})

    async def barrier(self, timeout_sec, *, persist=False):
        self._require_running()
        async def complete():
            await self._capture.queue.join()
            for port in self._ports.capture_ports:
                barrier = getattr(port, "barrier", None)
                if callable(barrier):
                    await barrier()
            await self._agent.drain_perception()
            while not self._agent.is_idle():
                self._require_running()
                await asyncio.sleep(0.02)
            if persist:
                await self._agent.flush()
                await self._memory.wait_background_tasks()
        await asyncio.wait_for(complete(), timeout_sec)
        self._require_running()
        self._emit("barrier_completed", {"persist": persist})

    def configure(self, settings: SessionSettings):
        if self._closing or self._closed or self._agent is None:
            raise RuntimeError("session cannot be configured")
        for name, value in asdict(settings).items():
            if value is not None:
                method = "set_vad_energy_threshold" if name == "vad_threshold" else "set_" + name
                getattr(self._agent, method)(value)

    async def apply_policy(self, policy: SessionPolicy, timeout_sec=60, *, persist=True):
        """Drain the old policy before admitting new direct inputs under the new one.

        Hosts with external CapturePorts must pause those producers at this boundary.
        """
        if not isinstance(policy, SessionPolicy):
            raise TypeError("apply_policy requires SessionPolicy")
        async def transition():
            async with self._admission_lock:
                await self.barrier(timeout_sec, persist=persist)
                await self._agent.memory.drain()
                self._require_running()
                self._agent.memory.set_write_enabled(policy.memory_writes == "read_write")
                self._policy = policy
                self._emit("policy_changed", asdict(policy))
        await asyncio.wait_for(transition(), timeout_sec)

    async def feedback(self, feedback: SessionFeedback):
        self._require_running()
        data = feedback.payload
        if feedback.kind == "playback":
            state = data.get("state")
            if state == "started":
                self._agent.mark_agent_audio_started(text=str(data.get("text") or ""), speech_id=str(data.get("output_id") or ""))
            elif state in {"ended", "stopped", "error"}:
                self._agent.mark_agent_audio_stopped(speech_id=str(data.get("output_id") or ""))
            else:
                raise ValueError("unsupported playback state")
        elif feedback.kind == "speech_boundary":
            await self._agent.finalize_user_speech(reason=str(data.get("reason") or "capture_finalized"))
        elif feedback.kind == "priority_speech":
            await self._agent.handle_priority_speech(
                action=str(data["action"]), capture_id=str(data["capture_id"]),
                timestamp_ms=data.get("timestamp_ms"), expect_final=data.get("expect_final", True))
        elif feedback.kind == "runtime_state":
            self._agent.report_runtime_state(**data)
        elif feedback.kind == "runtime_resolved":
            self._agent.resolve_runtime_state(**data)
        elif feedback.kind == "device_capabilities":
            self._agent.runtime.report_device_capabilities(**data)
        else:
            raise ValueError("unsupported session feedback")

    async def cancel(self, reason="user_cancel", *, tasks=True, output=True):
        self._require_running()
        if tasks:
            await self._agent.task_board.cancel_all()
        if output:
            await self._agent.interrupt_output(reason)

    def snapshot(self, *, include_perception=False):
        agent = self._agent
        if agent is None:
            return {"session_id": self.config.session_id, "state": "closed" if self._closed else "starting", "settings": {}}
        settings = {name: getattr(agent, name) for name in (
            "use_tts", "asr_enabled", "proactive_enabled", "output_voice", "thinking_enabled",
            "thinking_proactive_enabled", "thinking_effort", "thinking_budget")}
        settings["vad_threshold"] = agent.vad_energy_threshold
        state = ("closed" if self._closed else "closing" if self._closing else
                 "failed" if self._task is not None and self._task.done() else "active")
        result = {"session_id": self.config.session_id, "session_instance_id": self._instance_id,
            "state": state, "policy": asdict(self._policy),
            "settings": settings, "missions": agent.mission_state_snapshot(), "tasks": agent.task_state_snapshot(),
            "runtime": agent.runtime_snapshot(), "control": {**agent.tool_dispatch_snapshot(), **agent.output_snapshot()},
            "camera_control": agent.camera_control_snapshot()}
        if include_perception:
            result["perception"] = agent.perception.snapshot()
        return result

    def checkpoint(self):
        if not self._closed:
            raise RuntimeError("close the session before retaining its checkpoint")
        return self._checkpoint or SessionCheckpoint(self.config.session_id)

    def events(self, after_seq=0):
        if after_seq and self._events and after_seq < self._events[0].seq - 1:
            raise RuntimeError("session event cursor expired")
        return tuple(e for e in self._events if e.seq > after_seq)

    async def stream_events(self):
        if self._stream_active:
            raise RuntimeError("session already has an event stream consumer")
        self._stream_active = True
        self._diagnostic("output_stream_attached", {"after_seq": self._seq})
        initial = self.events()
        try:
            for event in initial:
                yield event
            while not self._closed or not self._stream.empty():
                event = await self._stream.get()
                if event is None:
                    break
                yield event
        finally:
            self._stream_active = False
            self._diagnostic("output_stream_detached", {"closed": self._closed, "queue_depth": self._stream.qsize()})

    async def wait(self):
        if self._task is None:
            raise RuntimeError("session has not started")
        failure = asyncio.create_task(self._stream_failed.wait())
        try:
            await asyncio.wait((self._task, failure), return_when=asyncio.FIRST_COMPLETED)
            if failure.done() and self._stream_failed.is_set():
                raise RuntimeError("session event consumer exceeded its queue capacity")
            if not self._closing:
                self._task.result()
                raise RuntimeError("agent session stopped unexpectedly")
        finally:
            failure.cancel()
            await asyncio.gather(failure, return_exceptions=True)

    def _runtime_finished(self, task):
        exc = None if task.cancelled() else task.exception()
        if not self._closing:
            from utils.error_capture import capture_agent_error
            with monitor_session(self.config.session_id, instance_id=self._instance_id, enabled=self._monitor_enabled):
                capture_agent_error(node="agent_session.runtime", exc=exc,
                    message=str(exc) if exc else "agent session stopped unexpectedly",
                    component="agent_session", impact="fatal", handled=False)
            self._observe("runtime", "runtime_failed", {"error": str(exc) if exc else "agent session stopped unexpectedly",
                "error_type": type(exc).__name__ if exc else "RuntimeError",
                "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc else ""})

    def _observe(self, component, event_type, payload):
        payload = {**payload, "session_id": self.config.session_id, "session_instance_id": self._instance_id}
        if component == "perception" and event_type == "capture_event":
            self._note_first_io("input", str(payload.get("type") or "unknown"),
                                source_id=payload.get("sdk_id", ""), source_timestamp_ms=payload.get("source_ts", 0))
        if component == "runtime" and event_type == "runtime_started":
            self._started.set()
        business = {("output", "dialogue_text"): "text", ("output", "dialogue_delta"): "text_delta",
            ("output", "audio_chunk"): "audio", ("output", "audio_end"): "audio_end",
            ("output", "output_interrupted"): "output_interrupted", ("brain", "stop_audio"): "output_interrupted"}
        kind = business.get((component, event_type))
        if kind:
            content = dict(payload)
            output_id = str(content.get("output_id") or content.get("task_id") or "")
            if not output_id:
                if kind == "text" or not self._output_id:
                    self._output_id = uuid4().hex
                output_id = self._output_id
            self._output_id = output_id
            content["output_id"] = output_id
            if kind == "audio":
                content["data"] = base64.b64decode(content.pop("audio_b64", ""))
                content["encoding"] = "wav"
            self._emit(kind, content)
        if component == "runtime" and event_type == "turn_started":
            self._turns[payload.get("turn_id")] = payload
        elif component == "runtime" and event_type == "turn_finished":
            before = self._turns.pop(payload.get("turn_id"), {})
            self._emit("turn_completed", {"correlation_id": (before.get("input") or {}).get("correlation_id", ""),
                "turn_id": payload.get("turn_id", ""), "error_id": payload.get("error_id", ""),
                "source_timestamp_ms": before.get("source_timestamp_ms", 0), "scope": payload.get("scope"),
                "status": payload.get("status", "completed"), "action": payload.get("final_action", ""),
                "text": payload.get("final_text", ""), "error": payload.get("error", ""), "duration_ms": payload.get("duration_ms", 0)})
        if component == "perception" and event_type == "realtime_asr_result":
            self._emit("transcript", payload)
        if (event_type == "error" or event_type.endswith(("_error", "_failed"))) and not event_type.startswith("dispatch_"):
            self._emit("error", {"source": component, "event": event_type,
                "fatal": event_type != "agent_tool_error" and not (payload.get("handled") and payload.get("impact") in {"degraded", "background_error"}), **payload})
        if component == "tool_dispatch" and event_type.startswith("dispatch_"):
            self._emit("tool_event", {"event": event_type, **payload})
        from utils.observer import NoOpTraceObserver, emit_event
        with monitor_session(self.config.session_id, instance_id=self._instance_id, enabled=self._monitor_enabled):
            emit_event(component, event_type, {**payload, **({"_session_business_event": True} if kind else {})},
                       observer=self._ports.trace_sink if self._ports.trace_sink is not None else NoOpTraceObserver())

    async def close(self, *, reason="session_close"):
        async with self._close_lock:
            if self._closed:
                return
            closing_started = time.perf_counter()
            self._diagnostic("closing", {"reason": reason})
            self._closing = True
            self._capture.close()
            errors = []
            async def cleanup(operation, stage):
                try:
                    with lifecycle_stage(stage, phase="shutdown"):
                        await asyncio.wait_for(operation, 10)
                except BaseException as exc:
                    errors.append(exc)
            with monitor_session(self.config.session_id, instance_id=self._instance_id, enabled=self._monitor_enabled):
                if self._agent is not None:
                    await cleanup(self._agent.task_board.cancel_all(), "agent.shutdown.cancel_tasks")
                    await cleanup(self._agent.interrupt_output(reason), "agent.shutdown.interrupt_output")
                if self._task is not None:
                    self._task.cancel()
                    await asyncio.gather(self._task, return_exceptions=True)
                if self._agent is not None:
                    await cleanup(self._agent.close(), "agent.shutdown.runtime")
                    if not errors:
                        self._checkpoint = SessionCheckpoint(self.config.session_id, self._agent.session_context())
                # These owners are idempotent; also close them if Agent teardown failed.
                if self._tool_dispatcher is not None:
                    await cleanup(self._tool_dispatcher.close(), "agent.shutdown.tool_dispatch")
                if self._frames is not None:
                    await cleanup(self._frames.close(), "agent.shutdown.frame_store")
                close_llm = getattr(self._llm_client, "aclose", None)
                if callable(close_llm):
                    await cleanup(close_llm(), "agent.shutdown.llm")
            self._emit("session_closed", {"ok": not errors, "reason": reason,
                "duration_ms": round((time.perf_counter() - closing_started) * 1000, 3),
                "errors": [{"error_type": type(e).__name__, "error": str(e)[:2000]} for e in errors]})
            self._closed = True
            if self._stream_active:
                try:
                    self._stream.put_nowait(None)
                except asyncio.QueueFull:
                    self._stream_failed.set()
            self._owner._sessions.discard(self)
            clear_session_monitoring(self.config.session_id)
            if errors:
                raise RuntimeError("session cleanup failed: " + "; ".join(str(e) for e in errors)) from errors[0]


class AgentSessionFactory:
    """Own shared memory/executor and per-session algorithm resources."""

    def __init__(self, resources: SessionResources | None = None):
        self.resources = resources or SessionResources()
        self._memory = self._executor = None
        self._memory_key = None
        self._sessions = set()
        self._lock = asyncio.Lock()
        self._closed = False

    async def create(self, config: SessionConfig, *, ports: SessionPorts | None = None):
        instance_id = uuid4().hex
        started = time.perf_counter()
        registered = False
        with monitor_session(config.session_id, instance_id=instance_id, enabled=monitor_enabled(default=config.monitor_enabled)):
            record_event("agent_session.starting", {
                "component": "agent_session", "profile": config.profile,
                "memory_backend": config.memory_backend, "shared_memory": self._memory is not None,
            })
            session = None
            try:
                with lifecycle_stage("agent.startup.factory_lock"):
                    await self._lock.acquire()
                try:
                    if self._closed:
                        raise RuntimeError("session factory is closed")
                    if any(s.config.session_id == config.session_id for s in self._sessions):
                        raise ValueError("session_id is already active")
                    set_session_monitoring(config.session_id, config.monitor_enabled)
                    registered = True
                    with lifecycle_stage("agent.startup.imports"):
                        from main_agent.runtime.content.paths import memory_root
                        from .agent import _new_offloop_executor
                        from .memory.factory import create_memory_backend, session_state_root
                    with lifecycle_stage("agent.startup.storage"):
                        root = (Path(config.storage_root) if config.storage_root is not None else memory_root()).resolve()
                        if self.resources.memory_namespace is not None:
                            namespace_key = hashlib.sha256(self.resources.memory_namespace.encode("utf-8")).hexdigest()
                            root = root / "namespaces" / namespace_key
                        key = (root, config.memory_backend)
                        if self._memory is not None and key != self._memory_key:
                            raise ValueError("sessions sharing a factory must use the same memory configuration")
                    if self._memory is None:
                        with lifecycle_stage("agent.startup.memory", backend=config.memory_backend):
                            self._memory = create_memory_backend(root, backend=config.memory_backend,
                                maintain_facts=self.resources.maintain_facts, namespace=self.resources.memory_namespace)
                            self._memory_key = key
                            self._executor = _new_offloop_executor()
                            asyncio.get_running_loop().set_default_executor(self._executor)
                    if config.state_root is None:
                        config = replace(config, state_root=session_state_root(root, config.session_id))
                    session = EmbeddedAgentSession(config, ports or SessionPorts(), self,
                                                   instance_id=instance_id, startup_started=started)
                    self._sessions.add(session)
                    return await session._start()
                finally:
                    self._lock.release()
            except BaseException as exc:
                # _start may already have closed its resources and cleared this switch.
                record_event("agent_session.start_failed", {
                    "component": "agent_session", "status": "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    "error_type": type(exc).__name__, "error": str(exc)[:2000],
                })
                if not isinstance(exc, asyncio.CancelledError):
                    from utils.error_capture import capture_agent_error
                    capture_agent_error(node="agent_session.startup", exc=exc, operation="create",
                                        component="agent_session", impact="fatal", handled=False)
                exc.session_events = session.events() if session is not None else ()
                if registered and (session is None or session._closed):
                    clear_session_monitoring(config.session_id)
                raise

    async def close(self):
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            errors = []
            for session in tuple(self._sessions):
                try:
                    await session.close()
                except BaseException as exc:
                    errors.append(exc)
            try:
                if self._memory is not None:
                    await self._memory.close()
            except BaseException as exc:
                errors.append(exc)
            finally:
                self._memory = None
                if self._executor is not None:
                    from .agent import _new_offloop_executor
                    asyncio.get_running_loop().set_default_executor(_new_offloop_executor())
                    self._executor.shutdown(wait=False, cancel_futures=True)
                    self._executor = None
            if errors:
                raise RuntimeError("session factory cleanup failed") from errors[0]
