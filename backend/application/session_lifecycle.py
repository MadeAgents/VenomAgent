# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Own independent conversation runtimes."""
from __future__ import annotations

import asyncio
import itertools
import logging
import traceback
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory
from typing import Any, Awaitable, Callable

from backend.protocol.session import SessionError
from main_agent.contracts.session import AgentSession, SessionCheckpoint
from utils.observer import NoOpTraceObserver, emit_event, observer_context
from utils.telemetry import (clear_session_monitoring, monitor_enabled, monitor_session,
                             set_session_monitoring)


@dataclass
class SessionEntry:
    session_id: str
    generation: int = 0
    state: str = "cleared"
    session: AgentSession | None = None
    capture: Any = None
    task: asyncio.Task | None = None
    retained: SessionCheckpoint | None = None
    native_default_state: bool = False
    directory: TemporaryDirectory | None = None
    monitor_enabled: bool = True
    use_tts: bool | None = None
    asr_enabled: bool | None = None
    proactive_enabled: bool | None = None
    clear_on_disconnect: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    instance_id: str = ""


class SessionObserver:
    """A fixed incarnation token, including callbacks created before teardown."""
    mirrors_monitor = True

    def __init__(self, owner: "SessionLifecycle", entry: SessionEntry, delegate: Any) -> None:
        self.owner, self.entry, self.delegate = owner, entry, delegate
        self.generation = entry.generation
        self.instance_id = entry.instance_id
        self.monitor_enabled = entry.monitor_enabled

    def emit(self, component: str, event_type: str, payload: dict | None = None) -> None:
        active = self.entry.state == "active" and self.generation == self.entry.generation
        content = {**dict(payload or {}), "session_id": self.entry.session_id,
                   "_session_generation": self.generation}
        content.setdefault("session_instance_id", self.instance_id)
        if not active:
            content["_stale_session_event"] = True
        # Stale callbacks must stay out of the live protocol, while retaining
        # their original instance in durable diagnostics during teardown.
        with monitor_session(self.entry.session_id, instance_id=content["session_instance_id"],
                             enabled=self.monitor_enabled):
            emit_event(component, event_type, content,
                       observer=self.delegate if active else NoOpTraceObserver())


class SessionLifecycle:
    def __init__(self, factory: Callable[..., Awaitable[tuple[AgentSession, Any]]], observer: Callable[[], Any],
                 on_event: Callable[..., Awaitable[None]] | None = None) -> None:
        self.factory, self.observer, self.on_event = factory, observer, on_event
        self.entries: dict[str, SessionEntry] = {}
        self.bindings: dict[str, dict[str, int]] = {}
        # Only session_open opts a connection into conversation routing.
        # Ordinary clients may send legacy transport labels as session IDs.
        self._explicit_sessions: dict[str, set[str]] = {}
        self.failure = asyncio.Event()
        self.stopping = False
        self._generations = itertools.count(1)
        self._cleanup_tasks: set[asyncio.Task] = set()

    def scoped_observer(self, entry: SessionEntry) -> SessionObserver:
        return SessionObserver(self, entry, self.observer())

    def prepare_default(self) -> tuple[SessionEntry, SessionObserver]:
        self.stopping = False
        self.failure.clear()
        entry = self.entries.setdefault("default", SessionEntry("default"))
        entry.generation = next(self._generations)
        entry.instance_id = ""
        entry.state = "active"
        entry.native_default_state = True
        entry.monitor_enabled = set_session_monitoring("default", None)
        return entry, self.scoped_observer(entry)

    def adopt_default(self, session: AgentSession, capture: Any, observer: Any) -> None:
        entry = self.entries["default"]
        entry.session, entry.capture = session, capture
        entry.use_tts = session.config.use_tts
        entry.asr_enabled = session.config.asr_enabled
        entry.proactive_enabled = session.config.proactive_enabled
        self._start(entry, observer)

    def _start(self, entry: SessionEntry, observer: Any) -> None:
        session, generation = entry.session, entry.generation
        entry.instance_id = str(session.snapshot().get("session_instance_id") or "")
        observer.instance_id = entry.instance_id
        async def outputs():
            async for event in session.stream_events():
                if self.on_event is not None:
                    await self.on_event(event, generation)
        async def supervise():
            waiter = asyncio.create_task(session.wait())
            stream = asyncio.create_task(outputs())
            try:
                done, _ = await asyncio.wait((waiter, stream), return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in (waiter, stream):
                    task.cancel()
                await asyncio.gather(waiter, stream, return_exceptions=True)
        with observer_context(observer), monitor_session(entry.session_id, instance_id=entry.instance_id,
                                                        enabled=entry.monitor_enabled):
            entry.task = asyncio.create_task(supervise(), name=f"agent-session:{entry.session_id}")
        entry.task.add_done_callback(lambda task: self._finished(entry, task))

    def _finished(self, entry: SessionEntry, task: asyncio.Task) -> None:
        exc = None if task.cancelled() else task.exception()
        if entry.task is task and entry.state == "active":
            self.scoped_observer(entry).emit('runtime', 'runtime_failed', {
                'error': str(exc) if exc is not None else 'conversation runtime stopped unexpectedly',
                'error_type': type(exc).__name__ if exc is not None else 'RuntimeError',
                'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc is not None else ''})
            entry.state = "failed"
            if entry.session_id == "default":
                self.failure.set()

    async def watch(self) -> None:
        await self.failure.wait()
        raise RuntimeError("default conversation runtime stopped unexpectedly")

    async def open(self, sid: str, client_id: str, *, monitor: bool | None = None,
                   use_tts: bool | None = None, asr_enabled: bool | None = None,
                   proactive_enabled: bool | None = None, clear_on_disconnect: bool | None = None) -> SessionEntry:
        if self.stopping or self.observer() is None:
            raise SessionError("agent_not_ready", "Start the backend agent before opening a conversation")
        entry = self.entries.setdefault(sid, SessionEntry(sid))
        async with entry.lock:
            if self.entries.get(sid) is not entry:
                return await self.open(sid, client_id, monitor=monitor, use_tts=use_tts,
                                       asr_enabled=asr_enabled, proactive_enabled=proactive_enabled,
                                       clear_on_disconnect=clear_on_disconnect)
            ephemeral = bool(clear_on_disconnect)
            if sid == "default" and ephemeral:
                raise SessionError("invalid_session_config", "clear_on_disconnect requires a named conversation")
            if entry.state == "active" and clear_on_disconnect is not None and entry.clear_on_disconnect != ephemeral:
                raise SessionError("session_config_conflict", "Close the conversation before changing clear_on_disconnect")
            settings = entry.session.snapshot()["settings"] if entry.state == "active" and entry.session is not None else {}
            effective_proactive = settings.get("proactive_enabled", entry.proactive_enabled)
            if entry.state == "active" and proactive_enabled is not None and effective_proactive != proactive_enabled:
                raise SessionError("session_config_conflict", "Close the conversation before changing proactive_enabled")
            effective_tts = settings.get("use_tts", entry.use_tts)
            if entry.state == "active" and use_tts is not None and effective_tts != use_tts:
                raise SessionError("session_config_conflict", "Close the conversation before changing use_tts")
            effective_asr = settings.get("asr_enabled", entry.asr_enabled)
            if entry.state == "active" and asr_enabled is not None and effective_asr != asr_enabled:
                raise SessionError("session_config_conflict", "Close the conversation before changing asr_enabled")
            if (entry.state == "active" and monitor is not None
                    and entry.monitor_enabled != monitor_enabled(default=monitor)):
                raise SessionError("session_config_conflict", "Close the conversation before changing monitor_enabled")
            if entry.state != "active":
                if entry.session is not None:
                    if entry.task is not None:
                        entry.task.cancel()
                        await asyncio.gather(entry.task, return_exceptions=True)
                    with monitor_session(sid):
                        await entry.session.close()
                entry.generation = next(self._generations)
                entry.state = "active"
                entry.monitor_enabled = set_session_monitoring(sid, monitor)
                entry.use_tts = use_tts
                entry.asr_enabled = asr_enabled
                entry.proactive_enabled = proactive_enabled
                entry.clear_on_disconnect = ephemeral
                if (sid != "default" or not entry.native_default_state) and entry.directory is None:
                    entry.directory = TemporaryDirectory(prefix="venom-session-")
                scoped = self.scoped_observer(entry)
                try:
                    with observer_context(scoped), monitor_session(sid):
                        entry.session, entry.capture = await self.factory(entry, scoped)
                    self._start(entry, scoped)
                    await asyncio.sleep(0)
                    if entry.task.done():
                        await entry.task
                        raise RuntimeError("conversation runtime exited during startup")
                except BaseException:
                    entry.state = "failed"
                    try:
                        if entry.task is not None:
                            entry.task.cancel()
                            await asyncio.gather(entry.task, return_exceptions=True)
                        if entry.session is not None:
                            with monitor_session(sid):
                                await entry.session.close()
                    finally:
                        entry.session = entry.capture = entry.task = None
                        if ephemeral:
                            self._forget(entry)
                    raise
            if not self._explicit_sessions.get(client_id):
                # A client may have sent input before opening an explicit session.
                # Drop that implicit default subscription when it opts in.
                self.bindings.pop(client_id, None)
            self.bindings.setdefault(client_id, {})[sid] = entry.generation
            self._explicit_sessions.setdefault(client_id, set()).add(sid)
            return entry

    async def resolve(
        self, sid: str, client_id: str, *, force_default: bool = False,
    ) -> SessionEntry:
        """Resolve input without ever creating or reopening an Agent.

        Device media belongs to the physical runtime. Other connections use
        default until they explicitly open conversations; after opting in,
        mismatched and stale inputs must fail rather than fall back to default.
        """
        if self.stopping or self.observer() is None:
            raise SessionError("agent_not_ready", "Start the backend agent before sending input")
        explicit = self._explicit_sessions.get(client_id)
        if force_default or not explicit:
            sid = "default"
        elif sid not in explicit:
            raise SessionError("session_not_open", "Explicitly open this conversation on this connection before sending input")
        entry = self.entries.get(sid)
        if entry is None:
            raise SessionError("agent_not_ready", "Start the backend agent before sending input")
        if entry.state != "active":
            raise SessionError("session_not_active", "Explicitly open the conversation before sending input")
        bound = self.bindings.setdefault(client_id, {})
        if sid in bound and bound[sid] != entry.generation:
            raise SessionError("session_not_active", "Reopen this connection's conversation after cleanup")
        bound[sid] = entry.generation
        return entry

    async def close(self, sid: str, *, clear: bool = False, orphan_only: bool = False) -> str:
        entry = self.entries.setdefault(sid, SessionEntry(sid))
        async with entry.lock:
            if orphan_only and any(sid in bound for bound in self.bindings.values()):
                return entry.state
            if entry.state == "cleared" or (entry.state == "closed" and not clear):
                if clear and not any(sid in bound for bound in self.bindings.values()):
                    self._forget(entry)
                return entry.state
            entry.state = "closing"
            entry.generation = next(self._generations)
            errors = []
            if entry.session is not None:
                with monitor_session(sid):
                    try:
                        await entry.session.close(reason="session_clear" if clear else "session_close")
                        if not clear:
                            entry.retained = entry.session.checkpoint()
                    except Exception as exc:
                        errors.append(exc)
                    if entry.task is not None:
                        entry.task.cancel()
                        await asyncio.gather(entry.task, return_exceptions=True)
            entry.session = entry.capture = entry.task = None
            entry.state = "cleared" if clear else "closed"
            if clear:
                entry.retained = None
                entry.native_default_state = False
            if clear and entry.directory is not None:
                entry.directory.cleanup()
                entry.directory = None
            if clear:
                clear_session_monitoring(sid)
                if entry.clear_on_disconnect:
                    observer = self.observer()
                    discard = getattr(observer, "discard_session", None)
                    if callable(discard):
                        discard(sid)
                if not any(sid in bound for bound in self.bindings.values()):
                    self._forget(entry)
            if errors:
                raise RuntimeError("conversation cleanup failed: " + "; ".join(str(exc) for exc in errors)) from errors[0]
            return entry.state

    def _forget(self, entry: SessionEntry) -> None:
        if entry.session_id == "default":
            return
        if self.entries.get(entry.session_id) is entry:
            self.entries.pop(entry.session_id)
        clear_session_monitoring(entry.session_id)
        if entry.directory is not None:
            entry.directory.cleanup()
            entry.directory = None

    async def barrier(self, sid: str, client_id: str, *, timeout_sec: float = 60) -> str:
        entry = await self.resolve(sid, client_id)
        async with entry.lock:
            if entry.state != "active" or entry.task is None or entry.task.done():
                raise SessionError("session_not_active", "Conversation stopped before processing barrier")
            await entry.session.barrier(timeout_sec)
            if entry.task.done() or entry.state != "active":
                raise SessionError("session_not_active", "Conversation stopped during processing barrier")
            return entry.state

    def accepts_output(self, payload: dict[str, Any]) -> bool:
        generation = payload.get("_session_generation")
        if generation is None:
            return True
        entry = self.entries.get(str(payload.get("session_id") or "default"))
        terminal_error = payload.get('type') == 'runtime_event' and payload.get('event_type') == 'runtime_failed'
        return bool(entry and (entry.state == 'active' or (entry.state == 'failed' and terminal_error))
                    and entry.generation == generation)

    def subscribed(self, client_id: str, sid: str) -> bool:
        bound = self.bindings.get(client_id)
        if not bound:
            return sid == "default"
        if sid not in bound:
            return False
        entry = self.entries.get(sid)
        return entry is None or entry.state != "active" or bound[sid] == entry.generation

    def disconnect(self, client_id: str) -> None:
        bound = self.bindings.pop(client_id, {})
        self._explicit_sessions.pop(client_id, None)
        for sid in bound:
            entry = self.entries.get(sid)
            if entry is None or sid == "default":
                continue
            if entry.clear_on_disconnect or entry.state == "cleared":
                task = asyncio.create_task(self.close(sid, clear=True, orphan_only=True),
                                           name=f"session-disconnect-cleanup:{sid}")
                self._cleanup_tasks.add(task)
                task.add_done_callback(self._cleanup_finished)

    def _cleanup_finished(self, task: asyncio.Task) -> None:
        self._cleanup_tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            logging.getLogger(__name__).error("Disconnected session cleanup failed",
                                             exc_info=(type(exc), exc, exc.__traceback__))

    async def stop(self) -> None:
        self.stopping = True
        if self._cleanup_tasks:
            await asyncio.gather(*tuple(self._cleanup_tasks), return_exceptions=True)
        errors = []
        for sid in list(self.entries):
            try:
                await self.close(sid, clear=True)
            except Exception as exc:
                errors.append(exc)
            finally:
                clear_session_monitoring(sid)
        self.entries.clear()
        self.bindings.clear()
        self._explicit_sessions.clear()
        if errors:
            raise RuntimeError("conversation shutdown failed") from errors[0]
