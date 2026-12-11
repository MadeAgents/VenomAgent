# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Own backend I/O and embed Agent sessions through their public boundary."""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from main_agent import AgentSessionFactory
from main_agent.contracts.session import AgentSession, SessionConfig, SessionPorts, SessionFeedback
from config import audio_source, embodiment_id, memory_backend_name, video_source
from utils.observer import InMemoryTraceObserver, UnifiedObserver, set_default_observer
from utils.telemetry import lifecycle_stage, record_event, start_monitor, stop_monitor

from .device_runtime import resolve_agent_bindings


class AgentLifecycle:
    """The host owns transport bindings; the factory owns algorithm resources."""

    def __init__(self, runtime: Any, *, observe_events: Callable[[], Awaitable[None]],
                 close_transports: Callable[[], Awaitable[None]], sessions: Any = None) -> None:
        self.runtime = runtime
        self._observe_events = observe_events
        self._close_transports = close_transports
        self.sessions = sessions
        self._tool_pool = None
        self._session_factory = None

    def effective_video_source(self) -> str:
        return video_source()

    def effective_audio_source(self) -> str:
        return audio_source()

    async def resolve_agent_bindings(self, selected: str, *, observer=None):
        return resolve_agent_bindings(selected, observer=observer)

    async def rebuild_from_declaration(self, sdk_id: str) -> None:
        # The registry only schedules this when the agent-facing catalog
        # digest changed; identical reconnects never reach here.
        from .device_registry import device_registry
        if self.runtime.running and device_registry.catalog_digest() != getattr(self, "_declaration_digest", None):
            await self.stop()
            await self.start()

    async def start(self, *, requested_timestamp_ms: int | None = None, lock_wait_ms: float = 0) -> None:
        if self.runtime.running:
            return
        if self.sessions is None:
            raise RuntimeError("backend conversation lifecycle is required")
        started = time.perf_counter()
        # Start recording before bindings, imports or Session resources can fail.
        start_monitor(provider=self.runtime.brain_config.vl.provider,
            model=self.runtime.brain_config.vl.model, capture_source=self.effective_video_source(),
            audio_source=self.effective_audio_source(), proactive_enabled=self.runtime.proactive_enabled)
        record_event("backend.starting", {"component": "backend", "session_id": "default",
            "requested_timestamp_ms": requested_timestamp_ms or int(time.time() * 1000),
            "lock_wait_ms": round(lock_wait_ms, 3)})
        self.runtime.tasks = []
        self.runtime.browser_preview_jpeg = None
        self.runtime.browser_preview_revision = 0
        self.runtime.observer = UnifiedObserver(InMemoryTraceObserver(max_events=50_000))
        set_default_observer(self.runtime.observer)
        try:
            with lifecycle_stage("backend.startup.bindings", session_id="default"):
                from .device_registry import device_registry
                from .shared_tools import SharedToolPool

                from .binding import device_bindings
                device_bindings.refresh()
                self.runtime.agent_bindings = await self.resolve_agent_bindings(embodiment_id())
                self._declaration_digest = device_registry.catalog_digest()
                self._tool_pool = SharedToolPool(self.runtime.agent_bindings.tool_bindings)
            self._session_factory = AgentSessionFactory()
            with lifecycle_stage("backend.startup.session", session_id="default"):
                entry, observer = self.sessions.prepare_default()
                session, capture = await self.create_session(entry, observer)
                self.sessions.adopt_default(session, capture, observer)
            self.runtime.running = True
            self.runtime.tasks.append(asyncio.create_task(self.run(), name="water-pipeline"))
            record_event("backend.started", {"component": "backend", "session_id": "default",
                "duration_ms": round((time.perf_counter() - started) * 1000, 3)})
        except BaseException as exc:
            record_event("backend.start_failed", {"component": "backend", "session_id": "default",
                "error_type": type(exc).__name__, "error": str(exc)[:2000],
                "duration_ms": round((time.perf_counter() - started) * 1000, 3)})
            await self.stop()
            raise

    async def run(self) -> None:
        agent_task = asyncio.create_task(self.sessions.watch(), name="water-agent-sessions")
        observer_task = asyncio.create_task(self._observe_events(), name="water-observer")
        self.runtime.tasks.extend([agent_task, observer_task])
        try:
            done, pending = await asyncio.wait({agent_task, observer_task}, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if not task.cancelled() and (exc := task.exception()) is not None:
                    print(f"[pipeline] task failed: {type(exc).__name__}: {exc}", flush=True)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            self.runtime.running = False

    async def create_session(self, entry: Any, observer: Any) -> tuple[AgentSession, Any]:
        from .device_io.capture import DeviceCapturePort
        from backend.protocol.session import SessionError

        bindings = self.runtime.agent_bindings
        if bindings is None or self._session_factory is None:
            raise SessionError("agent_not_ready", "Backend runtime is unavailable")
        default = entry.session_id == "default"
        entry.use_tts = self.runtime.use_tts if entry.use_tts is None else entry.use_tts
        entry.asr_enabled = self.runtime.asr_enabled if entry.asr_enabled is None else entry.asr_enabled
        entry.proactive_enabled = self.runtime.proactive_enabled if entry.proactive_enabled is None else entry.proactive_enabled
        capture = bindings.input_bridge if default else DeviceCapturePort(session_id=entry.session_id)
        from .binding import device_bindings
        capture.set_bindings(device_bindings.for_session(entry.session_id).snapshot())
        if default:
            reopen = getattr(capture, "reopen", None)
            if callable(reopen):
                reopen()
        config = SessionConfig(
            session_id=entry.session_id, profile=os.environ.get("VENOM_SESSION_PROFILE", "default"),
            memory_backend=memory_backend_name(),
            state_root=Path(entry.directory.name) if entry.directory else None,
            checkpoint=entry.retained, monitor_enabled=entry.monitor_enabled,
            use_tts=entry.use_tts, asr_enabled=entry.asr_enabled, proactive_enabled=entry.proactive_enabled,
            output_voice=self.runtime.output_voice, model_type=self.runtime.model_type,
            vad_threshold=self.runtime.vad_threshold,
            capability_prompt=bindings.capability_prompt, context_prompt=bindings.device_prompt,
            capability_profile=bindings.identity, persistent_frames=default, allow_missing_model=default,
        )
        session = await self._session_factory.create(config, ports=SessionPorts(
            capture_ports=bindings.capture_ports if default else (capture,),
            tool_bindings=self._tool_pool.bindings() if self._tool_pool else (), trace_sink=observer))
        from .device_binding import DEGRADED_CAPABILITY_PROMPT
        await session.feedback(SessionFeedback("device_capabilities", {
            "action": "snapshot", "profile": bindings.identity,
            "tools": [item.spec.name for item in bindings.tool_bindings],
            "resources": dict(bindings.capabilities),
            "manual_available": bool(bindings.capability_prompt)
                and bindings.capability_prompt != DEGRADED_CAPABILITY_PROMPT,
        }))
        if default:
            self.runtime.agent_session, self.runtime.capture_input = session, capture
        return session, capture

    async def stop(self, *, close_clients: bool = False) -> None:
        async with self.runtime.stop_lock:
            started = time.perf_counter()
            record_event("backend.stopping", {"component": "backend", "session_id": "default"})
            self.runtime.running = False
            errors = []
            async def cleanup(operation, stage):
                try:
                    with lifecycle_stage(stage, phase="shutdown", session_id="default"):
                        await operation
                except Exception as exc:
                    errors.append(exc)
            if self.sessions is not None:
                await cleanup(self.sessions.stop(), "backend.shutdown.sessions")
            if self._tool_pool is not None:
                await cleanup(self._tool_pool.close(), "backend.shutdown.tools")
                self._tool_pool = None
            if self._session_factory is not None:
                await cleanup(self._session_factory.close(), "backend.shutdown.agent_resources")
                self._session_factory = None
            await cleanup(self._close_transports(), "backend.shutdown.transports")
            if self.runtime.capture_input is not None:
                self.runtime.capture_input.close()
            tasks = [task for task in self.runtime.tasks
                     if task is not asyncio.current_task() and not task.done()]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self.runtime.tasks = []
            self.runtime.observer = None
            self.runtime.agent_session = None
            self.runtime.browser_preview_jpeg = None
            self.runtime.browser_preview_revision = 0
            self.runtime.agent_bindings = None
            self.runtime.capture_input = None
            set_default_observer(None)
            if close_clients:
                for ws in list(self.runtime.clients):
                    await cleanup(ws.close(code=1001, reason="server shutdown"), "backend.shutdown.connections")
                self.runtime.clients.clear()
            record_event("backend.stopped", {"component": "backend", "session_id": "default",
                "duration_ms": round((time.perf_counter() - started) * 1000, 3), "ok": not errors,
                "errors": [{"error_type": type(e).__name__, "error": str(e)[:2000]} for e in errors]})
            await asyncio.to_thread(stop_monitor, reason="pipeline_stopped")
            if errors:
                raise RuntimeError("backend shutdown failed: " + "; ".join(str(e) for e in errors)) from errors[0]
