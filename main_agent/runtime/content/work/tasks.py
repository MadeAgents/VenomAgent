# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from dataclasses import dataclass

from main_agent.runtime.content.work.contracts import (
    DEFAULT_TASK_PRIORITY,
    TERMINAL_TASK_STATES,
    Task,
    TaskOrigin,
    TaskPauseReason,
    TaskPurpose,
    TaskState,
)
from main_agent.runtime.content.work.task_notes import MAX_TASK_NOTES, MAX_TASK_NOTES_CHARS, TaskNote

ExecutionPhase = str
_STUCK_TEXT = "导航卡住"
_TOOL_STALL_SEC = 120.0
# A body-moving tool in flight whose SLAM pose holds still this long is stuck,
# even before the tool's own (much longer) timeout fires.
_POSE_FREEZE_SEC = 60.0
_SUSPEND_RECHECK_SEC = 60.0
_SUSPEND_STUCK_MESSAGE = "挂起一分钟后 {reason} 仍未解除，任务已取消"
_SUSPEND_REASONS = ("sdk_busy", "sdk_channel_disconnected", "sdk_channel_closed")

_POSE_RE = re.compile(
    r"SLAM 位姿 x=([+-]?\d+(?:\.\d+)?), y=([+-]?\d+(?:\.\d+)?), 朝向 ([+-]?\d+(?:\.\d+)?)"
)


def _slam_pose(body: str) -> tuple[float, float, float] | None:
    match = _POSE_RE.search(str(body or ""))
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2)), float(match.group(3))


def _suspend_reason(message: str) -> str:
    """Return the blocker named in a suspend message, or empty."""

    text = str(message or "").lower()
    for reason in _SUSPEND_REASONS:
        if reason in text:
            return reason
    return ""


def _now_ms() -> int:
    return int(time.time() * 1000)


logger = logging.getLogger(__name__)


TaskListener = Callable[[Task], Any]


class TaskStateError(ValueError):
    """Raised when a task mutation violates the runtime state machine."""


@dataclass(frozen=True, slots=True)
class ExecutionSnapshot:
    """Runtime-written progress for one task. Model tools do not own this."""

    tool: str = ""
    phase: str = "dispatched"
    text: str = ""
    body: str = ""
    updated_at: int = 0
    call_id: str = ""


_ALLOWED_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    "staged": frozenset({"queued", "cancelled", "failed"}),
    "queued": frozenset({"running", "paused", "cancelled", "failed"}),
    "running": frozenset({"paused", "completed", "failed", "cancelled"}),
    "paused": frozenset({"queued", "completed", "cancelled", "failed"}),
    "completed": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}


class TaskBoard:
    """Own task state and scheduling mechanics, but no scheduling policy.

    Terminal tasks are compacted, never kept forever: ``prune_terminal``
    removes them once the retention window has passed, always keeping the
    most recent ``terminal_keep`` entries as short-term context.
    """

    _PERSIST_DEBOUNCE_SEC = 0.5

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        terminal_keep: int = 5,
        terminal_retention_ms: int = 300_000,
        start_timeout_ms: int = 1_800_000,
        run_timeout_ms: int = 1_800_000,
    ) -> None:
        self._path = Path(path) if path is not None else None
        self.delivery_pending = lambda task_id: False
        self._terminal_keep = max(0, int(terminal_keep))
        self._terminal_retention_ms = max(0, int(terminal_retention_ms))
        self._start_timeout_ms = max(0, int(start_timeout_ms))
        self._run_timeout_ms = max(0, int(run_timeout_ms))
        (
            self._tasks,
            self._created_at,
            self._finished_at,
            loaded_state_order,
            self._notes,
        ) = self._load()
        self._order = {task.id: index for index, task in enumerate(self._tasks.values())}
        self._next_order = len(self._order)
        self._lock = asyncio.Lock()
        self._condition = asyncio.Condition()
        self._listeners: set[TaskListener] = set()
        self._revision = 0
        self._elapsed_ms = {task_id: 0 for task_id in self._tasks}
        self._running_since: dict[str, float] = {}
        self._state_order = loaded_state_order
        self._next_state_order = max(self._state_order.values(), default=-1) + 1
        for task_id in self._tasks:
            if task_id not in self._state_order:
                self._state_order[task_id] = self._next_state_order
                self._next_state_order += 1
        self._persist_pending: asyncio.Task[None] | None = None
        self._execution: dict[str, ExecutionSnapshot] = {}
        # Per-call execution state for tasks that issue several tool calls in
        # one turn; key is task_id -> call_id -> snapshot.
        self._execution_calls: dict[str, dict[str, ExecutionSnapshot]] = {}
        self._execution_holder: str = ""
        self._execution_listeners: set[Callable[[str, ExecutionSnapshot], Any]] = set()
        now = time.monotonic()
        self._progress_at: dict[str, float] = {
            task_id: now
            for task_id, task in self._tasks.items()
            if task.state == "running"
        }
        self._suspend_due: dict[str, float] = {}
        self._execution_waits: dict[str, str] = {}
        self._suspend_reason: dict[str, str] = {}
        self._suspend_reason_probe: Callable[[str], bool] | None = None
        # Pose-freeze tracking for the task holding the execution slot: the
        # last parsed SLAM pose and when it stopped changing.
        self._last_pose: dict[str, tuple[float, float, float]] = {}
        self._pose_frozen_since: dict[str, float] = {}
        self._moves_body_probe: Callable[[str], bool] | None = None
        for task_id, task in self._tasks.items():
            if task.state == "paused" and task.pause_reason == "blocked":
                self._arm_suspend_recheck(task_id, task.message, now)

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def terminal_retention_ms(self) -> int:
        return self._terminal_retention_ms

    def snapshot(self) -> tuple[Task, ...]:
        return tuple(sorted(self._tasks.values(), key=lambda item: self._order[item.id]))

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(str(task_id or "").strip())

    def notes_for(self, task_id: str) -> tuple[TaskNote, ...]:
        return self._notes.get(str(task_id or "").strip(), ())

    async def add_note(self, task_id: str, text: str, *, session_id: str) -> TaskNote:
        async with self._lock:
            task = self._require(task_id)
            if task.session_id != session_id or task.state != "running":
                raise TaskStateError("只能为当前会话正在执行的任务记录笔记")
            note = TaskNote(id=f"note_{uuid4().hex[:12]}", text=text.strip(), created_at_ms=_now_ms())
            notes = self.notes_for(task_id)
            duplicate = next((item for item in notes if item.text == note.text), None)
            if duplicate is not None:
                return duplicate
            if len(notes) >= MAX_TASK_NOTES or sum(len(item.text) for item in notes) + len(note.text) > MAX_TASK_NOTES_CHARS:
                raise TaskStateError("任务笔记已满，请依据已有记录继续执行，并在交接时说明新的关键结果")
            self._notes[task_id] = (*notes, note)
            await self._changed(task)
            return note

    def running(self) -> tuple[Task, ...]:
        return tuple(task for task in self.snapshot() if task.state == "running")

    def current_running(self) -> Task | None:
        tasks = self.running()
        return tasks[0] if tasks else None

    def paused(self) -> tuple[Task, ...]:
        return tuple(task for task in self.snapshot() if task.state == "paused")

    def has_paused(self) -> bool:
        return any(task.state == "paused" for task in self._tasks.values())

    def latest_paused(self, *, reason: TaskPauseReason | None = None) -> Task | None:
        tasks = tuple(task for task in self.paused() if reason is None or task.pause_reason == reason)
        if not tasks:
            return None
        return max(tasks, key=lambda task: self._state_order.get(task.id, -1))

    def review_focus(self) -> Task | None:
        """Return the only task eligible for periodic Task review."""

        return self.current_running() or self.latest_paused(reason="blocked")

    def elapsed_ms(self, task_id: str) -> int:
        """Return accumulated running time without expanding the Task contract."""

        task_id = str(task_id or "").strip()
        elapsed = self._elapsed_ms.get(task_id, 0)
        started = self._running_since.get(task_id)
        if started is not None:
            elapsed += max(0, round((time.monotonic() - started) * 1000))
        return elapsed

    def created_at_ms(self, task_id: str) -> int:
        """Wall-clock creation stamp; 0 when unknown (pre-upgrade projection)."""

        return int(self._created_at.get(str(task_id or "").strip(), 0))

    def finished_at_ms(self, task_id: str) -> int:
        """Wall-clock terminal stamp; 0 while the task is unfinished/unknown."""

        return int(self._finished_at.get(str(task_id or "").strip(), 0))

    def recent_completed(self, limit: int = 3, *, now_ms: int | None = None) -> tuple[Task, ...]:
        """Up to three recent completed results for Interaction's current panel."""

        return self._recent_terminal("completed", limit, now_ms=now_ms)

    def recent_failed(self, limit: int = 3, *, now_ms: int | None = None) -> tuple[Task, ...]:
        """Recent failures have their own quota and the same display expiry."""

        return self._recent_terminal("failed", limit, now_ms=now_ms)

    def _recent_terminal(
        self, state: TaskState, limit: int, *, now_ms: int | None = None,
    ) -> tuple[Task, ...]:
        """Recent results for Interaction, with a strict display expiry.

        Storage may retain its newest terminal tasks after expiry. Those records
        must still leave the current panel, even before housekeeping runs.
        """

        limit = max(0, int(limit))
        if not limit or not self._terminal_retention_ms:
            return ()
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        cutoff = now_ms - self._terminal_retention_ms
        tasks = (
            task for task in self._tasks.values()
            if task.state == state and self.finished_at_ms(task.id) > max(0, cutoff)
        )
        return tuple(sorted(
            tasks,
            key=lambda task: (self.finished_at_ms(task.id), self._state_order.get(task.id, -1)),
            reverse=True,
        )[:limit])

    def subscribe(self, listener: TaskListener) -> Callable[[], None]:
        self._listeners.add(listener)

        def unsubscribe() -> None:
            self._listeners.discard(listener)

        return unsubscribe

    async def submit(
        self,
        content: str,
        priority: int = DEFAULT_TASK_PRIORITY,
        *,
        origin: TaskOrigin = "user",
        purpose: TaskPurpose = "general",
        mission_id: str = "",
        session_id: str = "default",
        source_timestamp_ms: int = 0,
        explicitly_start: bool = False,
        memory_refs: tuple[str, ...] = (),
        memory_revision: int = 0,
    ) -> Task:
        task = Task.create(
            content,
            priority=priority,
            origin=origin,
            purpose=purpose,
            mission_id=mission_id,
            session_id=session_id,
            source_timestamp_ms=source_timestamp_ms,
            memory_refs=memory_refs,
            memory_revision=memory_revision,
        )
        async with self._lock:
            suspension_hold = any(
                item.state == "paused" and item.pause_reason == "blocked"
                for item in self._tasks.values()
            )
            self._tasks[task.id] = task
            self._order[task.id] = self._next_order
            self._state_order[task.id] = self._next_state_order
            self._elapsed_ms[task.id] = 0
            self._created_at[task.id] = int(time.time() * 1000)
            self._next_order += 1
            self._next_state_order += 1
            if explicitly_start and suspension_hold:
                self._explicitly_start_requests.append(task.id)
            await self._changed(task)
        return task


    async def update_memory_refs(self, task_id: str, refs: tuple[str, ...], revision: int) -> Task:
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.state in TERMINAL_TASK_STATES:
                raise TaskStateError("memory references require a live task")
            updated = task.model_copy(update={"memory_refs": refs, "memory_revision": revision})
            self._tasks[task_id] = updated
            await self._changed(updated)
            return updated

    async def create_staged(
        self,
        content: str,
        priority: int = DEFAULT_TASK_PRIORITY,
    ) -> Task:
        """Add a staged task: generated work that is not yet submitted for execution."""
        task = Task.create(content, priority=priority, state="staged")
        async with self._lock:
            self._tasks[task.id] = task
            self._order[task.id] = self._next_order
            self._state_order[task.id] = self._next_state_order
            self._elapsed_ms[task.id] = 0
            self._created_at[task.id] = int(time.time() * 1000)
            self._next_order += 1
            self._next_state_order += 1
            await self._changed(task)
        return task

    async def submit_staged(
        self,
        *,
        session_id: str = "default",
        source_timestamp_ms: int = 0,
    ) -> Task:
        """Submit the earliest staged task for FIFO execution."""
        staged = [task for task in self.snapshot() if task.state == "staged"]
        if not staged:
            raise TaskStateError("No staged tasks to submit")
        selected = min(staged, key=lambda item: self._order[item.id])
        selected = await self._replace(
            selected,
            session_id=str(session_id or "default"),
            source_timestamp_ms=max(0, int(source_timestamp_ms or 0)),
        )
        return await self.transition(selected.id, "queued")

    async def set_priority(self, task_id: str, priority: int) -> Task:
        task = self._require(task_id)
        if task.state in TERMINAL_TASK_STATES:
            raise TaskStateError(f"Task {task.id} is terminal")
        return await self._replace(task, priority=priority)

    def execution(self, task_id: str) -> ExecutionSnapshot | None:
        return self._execution.get(str(task_id or "").strip())

    def execution_holder(self) -> str:
        return self._execution_holder

    def subscribe_execution(
        self,
        listener: Callable[[str, ExecutionSnapshot], Any],
    ) -> Callable[[], None]:
        """Wake readers when execution text changes. The callback is not awaited."""

        self._execution_listeners.add(listener)

        def unsubscribe() -> None:
            self._execution_listeners.discard(listener)

        return unsubscribe

    def note_dispatch(self, task_id: str, tool: str, text: str, *, call_id: str = "") -> ExecutionSnapshot:
        """Record that a tool was issued. Claims the execution slot. Never awaits."""

        task_id = self._require(task_id).id
        previous = self._execution.get(task_id)
        snapshot = ExecutionSnapshot(
            tool=str(tool or "").strip(),
            phase="dispatched",
            text=str(text or "").strip(),
            body="",
            updated_at=_now_ms(),
            call_id=str(call_id or "").strip(),
        )
        self._remember_call(task_id, snapshot)
        self._execution_holder = task_id
        self._touch_progress(task_id)
        # A new tool call is a fresh motion window; discard any pose-freeze
        # evidence accumulated while the body was idle.
        self._last_pose.pop(task_id, None)
        self._pose_frozen_since.pop(task_id, None)
        return self._store_execution(
            task_id, snapshot, previous.text if previous is not None else "", always=True,
        )

    def note_body(self, body: str, *, stuck: bool = False) -> ExecutionSnapshot | None:
        """Attach a body/nav sample to the task holding the execution slot.

        An identical body is a no-op. A stuck sample rewrites ``text`` and
        leaves ``phase`` at ``running``.
        """

        task_id = self._execution_holder
        current = self._execution.get(task_id)
        if not task_id or current is None:
            return None
        sample = str(body or "").strip()
        self._track_pose_freeze(task_id, sample)
        if stuck and current.text == _STUCK_TEXT:
            return current
        if not stuck and sample == current.body:
            return current
        text = _STUCK_TEXT if stuck else current.text
        phase = "running"
        if (
            stuck
            and current.phase == "running"
            and current.text == text
            and current.body == sample
        ):
            return current
        snapshot = ExecutionSnapshot(
            tool=current.tool,
            phase=phase,
            text=text,
            body=sample,
            updated_at=_now_ms(),
            call_id=current.call_id,
        )
        return self._store_execution(task_id, snapshot, current.text)

    def note_progress(self, text: str) -> ExecutionSnapshot | None:
        """Rewrite the holding task's sentence. Does not release the slot or await."""

        task_id = self._execution_holder
        current = self._execution.get(task_id)
        if not task_id or current is None:
            return None
        sentence = str(text or "").strip()
        if not sentence or sentence == current.text:
            return current
        self._touch_progress(task_id)
        snapshot = ExecutionSnapshot(
            tool=current.tool,
            phase="running",
            text=sentence,
            body=current.body,
            updated_at=_now_ms(),
            call_id=current.call_id,
        )
        return self._store_execution(task_id, snapshot, current.text)

    def note_result(self, task_id: str, *, ok: bool, text: str, call_id: str = "") -> ExecutionSnapshot:
        """Record the tool outcome and release the slot when this task holds it."""

        task_id = self._require(task_id).id
        previous = self._execution.get(task_id)
        call_id = str(call_id or "").strip()
        snapshot = ExecutionSnapshot(
            tool=previous.tool if previous is not None else "",
            phase="finished" if ok else "failed",
            text=str(text or "").strip(),
            body=previous.body if previous is not None else "",
            updated_at=_now_ms(),
            call_id=call_id,
        )
        if call_id:
            call = self._execution_calls.get(task_id, {}).get(call_id)
            snapshot = ExecutionSnapshot(
                tool=call.tool if call is not None else snapshot.tool,
                phase=snapshot.phase,
                text=snapshot.text,
                body=call.body if call is not None else snapshot.body,
                updated_at=snapshot.updated_at,
                call_id=call_id,
            )
        self._remember_call(task_id, snapshot)
        if self._execution_holder == task_id and not self._calls_in_flight(task_id):
            self._execution_holder = ""
        self._touch_progress(task_id)
        return self._store_execution(
            task_id,
            snapshot,
            previous.text if previous is not None else "",
            always=True,
        )

    def _remember_call(self, task_id: str, snapshot: ExecutionSnapshot) -> None:
        if not snapshot.call_id:
            # Anonymous (single-call) bookkeeping replaces any call state.
            self._execution_calls.pop(task_id, None)
            return
        calls = self._execution_calls.setdefault(task_id, {})
        calls[snapshot.call_id] = snapshot

    def _calls_in_flight(self, task_id: str) -> tuple[str, ...]:
        """Call ids still dispatched/running; results of earlier calls settle here."""

        settled: list[str] = []
        for call_id, snapshot in self._execution_calls.get(task_id, {}).items():
            if snapshot.phase in {"dispatched", "running"}:
                settled.append(call_id)
        return tuple(settled)

    def _store_execution(
        self,
        task_id: str,
        snapshot: ExecutionSnapshot,
        previous_text: str,
        *,
        always: bool = False,
    ) -> ExecutionSnapshot:
        self._execution[task_id] = snapshot
        if not always and snapshot.text == previous_text:
            return snapshot
        for listener in tuple(self._execution_listeners):
            outcome = listener(task_id, snapshot)
            if not asyncio.iscoroutine(outcome):
                continue
            try:
                asyncio.get_running_loop().create_task(outcome)
            except RuntimeError:
                outcome.close()
        return snapshot

    async def set_message(self, task_id: str, message: str) -> Task:
        task = self._require(task_id)
        return await self._replace(task, message=str(message or "").strip())

    async def transition(
        self,
        task_id: str,
        state: TaskState,
        *,
        message: str | None = None,
        pause_reason: TaskPauseReason | None = None,
    ) -> Task:
        async with self._lock:
            task = self._require(task_id)
            if state == task.state and message is None and pause_reason is None:
                return task
            if state != task.state and state not in _ALLOWED_TRANSITIONS[task.state]:
                raise TaskStateError(f"Invalid task transition: {task.state} -> {state}")
            if state == "running":
                other = next((item for item in self.running() if item.id != task.id), None)
                if other is not None:
                    raise TaskStateError(f"Task {other.id} is already running")
            changes: dict[str, Any] = {"state": state}
            changes["pause_reason"] = (
                pause_reason or task.pause_reason or "user_requested"
                if state == "paused" else None
            )
            if message is not None:
                changes["message"] = str(message or "").strip()
            updated = Task.model_validate(task.model_copy(update=changes).model_dump())
            if state != task.state or updated.pause_reason != task.pause_reason:
                self._update_timing(
                    task.id,
                    previous=task.state,
                    current=state,
                    message=updated.message,
                    pause_reason=updated.pause_reason,
                )
                self._state_order[task.id] = self._next_state_order
                self._next_state_order += 1
            self._tasks[task.id] = updated
            await self._changed(updated)
            return updated

    async def manage(
        self,
        task_id: str,
        action: str,
        *, message: str | None = None, pause_reason: TaskPauseReason | None = None,
    ) -> Task:
        action = str(action or "").strip().lower()
        task = self._require(task_id)
        if pause_reason is not None and action != "pause":
            raise TaskStateError("pause_reason is only valid for pause")
        if action == "complete":
            if task.state == "completed":
                return task
            if not str(message or "").strip():
                raise TaskStateError("complete requires a completion message")
            if self.delivery_pending(task_id):
                raise TaskStateError("转达尚未交付，请等待播报收尾或补足被中断的内容后再完成。")
            return await self.transition(task_id, "completed", message=message)
        target: dict[str, TaskState] = {
            "pause": "paused",
            "resume": "queued",
            "cancel": "cancelled",
        }
        if action not in target:
            raise TaskStateError("action must be pause, resume, cancel, or complete")
        if action == "resume" and task.state != "paused":
            raise TaskStateError("resume requires a paused task")
        return await self.transition(
            task_id, target[action], message=message,
            pause_reason=(pause_reason or "user_requested") if action == "pause" else None,
        )

    async def cancel_all(self) -> tuple[Task, ...]:
        """Cancel every unfinished task as one board mutation.

        Update the whole board before notifying listeners so the scheduler
        cannot start a queued task when the running task is cancelled.
        """
        async with self._lock:
            cancelled: list[Task] = []
            for task in self.snapshot():
                if task.state in TERMINAL_TASK_STATES:
                    continue
                updated = Task.model_validate(
                    task.model_copy(update={"state": "cancelled", "pause_reason": None}).model_dump()
                )
                self._update_timing(task.id, previous=task.state, current="cancelled")
                self._tasks[task.id] = updated
                cancelled.append(updated)
            for task in cancelled:
                await self._changed(task)
            return tuple(cancelled)

    async def start_specific(self, task_id: str) -> Task:
        """Start one explicitly selected queued task, bypassing queue rank."""

        task = self._require(task_id)
        if task.state != "queued":
            raise TaskStateError(f"Task {task.id} is not queued")
        return await self.transition(task.id, "running")

    async def start_next(self) -> Task | None:
        """Start the earliest queued task when the execution slot is free."""
        if self.current_running() is not None:
            return None
        queued = [task for task in self.snapshot() if task.state == "queued"]
        if not queued:
            return None
        selected = min(queued, key=lambda item: self._order[item.id])
        return await self.transition(selected.id, "running")

    async def enforce_freshness(self) -> tuple[Task, ...]:
        """Fail tasks past their freshness limits and return them.

        A staged/queued task older than ``start_timeout_ms`` since creation,
        or a running task whose accumulated runtime exceeds
        ``run_timeout_ms``, transitions to ``failed`` with an explanatory
        message — the same abnormal termination listeners already handle.
        Either limit set to 0 stays disabled; tasks without a known creation
        stamp are never expired by the start limit.
        """

        if not (self._start_timeout_ms or self._run_timeout_ms):
            return ()
        now_ms = int(time.time() * 1000)
        due: list[tuple[str, str]] = []
        for task in self.snapshot():
            if task.state in TERMINAL_TASK_STATES:
                continue
            if self._start_timeout_ms > 0 and task.state in {"staged", "queued"}:
                created = self._created_at.get(task.id, 0)
                if created > 0 and now_ms - created > self._start_timeout_ms:
                    due.append((task.id, "超时未开始执行，自动终止"))
                    continue
            if self._run_timeout_ms > 0 and task.state == "running":
                elapsed = self.elapsed_ms(task.id)
                if elapsed > self._run_timeout_ms:
                    minutes = max(1, round(elapsed / 60_000))
                    due.append((task.id, f"执行超时（约 {minutes} 分钟），自动终止"))
        failed: list[Task] = []
        for task_id, message in due:
            try:
                failed.append(await self.transition(task_id, "failed", message=message))
            except TaskStateError:
                continue
        return tuple(failed)

    def set_execution_wait(self, task_id: str, reason: str) -> None:
        """Runtime-only wait exemption; cancellation and total deadlines still apply."""
        if reason:
            self._execution_waits[task_id] = reason
        elif self._execution_waits.pop(task_id, None) is not None:
            # Give the resumed execution its normal progress window.
            self._touch_progress(task_id)

    async def enforce_stalls(self) -> tuple[Task, ...]:
        """Fail a running task whose tool or progress has not changed for 2 minutes.

        The window is measured from the last dispatch or result. A tool still
        executing is exempt — its own timeout bounds the wait — unless the body
        reported the navigation as stuck, or a body-moving tool has held the
        SLAM pose frozen for a minute. Body samples do not count as progress.
        A task paused for a blocker such as sdk_busy is checked once, one
        minute later. It is cancelled only when that reason is still active.
        """

        now = time.monotonic()
        stopped: list[Task] = []
        for task in self.snapshot():
            if task.state != "running":
                continue
            if task.id in self._execution_waits:
                continue
            snapshot = self._execution.get(task.id)
            frozen = self._pose_frozen_since.get(task.id)
            if (
                frozen is not None
                and now - frozen >= _POSE_FREEZE_SEC
                and snapshot is not None
                and snapshot.phase in {"dispatched", "running"}
                and self._tool_moves_body(snapshot.tool)
            ):
                name = snapshot.tool or "工具"
                seconds = int(now - frozen)
                stopped.append(await self.transition(
                    task.id,
                    "failed",
                    message=f"{name} 在途执行，但 SLAM 位姿已连续 {seconds} 秒无变化，判定运动卡住，任务失败",
                ))
                self._pose_frozen_since.pop(task.id, None)
                continue
            started = self._progress_at.get(task.id)
            if started is None:
                started = self._running_since.get(task.id)
            if started is None or now - started < _TOOL_STALL_SEC:
                continue
            if snapshot is not None and snapshot.phase in {"dispatched", "running"}:
                if snapshot.text != _STUCK_TEXT:
                    continue
                name = snapshot.tool or "工具"
                message = f"{name} 已执行 2 分钟且没有进展，任务失败"
            else:
                message = "任务已超过 2 分钟没有进展，任务失败"
            try:
                stopped.append(await self.transition(task.id, "failed", message=message))
            except TaskStateError:
                continue
        for task_id, deadline in tuple(self._suspend_due.items()):
            if now < deadline:
                continue
            self._suspend_due.pop(task_id, None)
            reason = self._suspend_reason.pop(task_id, "")
            task = self.get(task_id)
            if (task is None or task.state != "paused"
                    or task.pause_reason != "blocked" or not reason):
                continue
            if not self._reason_still_active(reason):
                continue
            try:
                stopped.append(
                    await self.transition(
                        task_id,
                        "cancelled",
                        message=_SUSPEND_STUCK_MESSAGE.format(reason=reason),
                    )
                )
            except TaskStateError:
                continue
        return tuple(stopped)

    def set_suspend_reason_probe(self, probe: Callable[[str], bool] | None) -> None:
        """Report whether a suspend blocker, such as sdk_busy, is still true."""

        self._suspend_reason_probe = probe

    def set_moves_body_probe(self, probe: Callable[[str], bool] | None) -> None:
        """Report whether a tool name moves the body, for pose-freeze checks."""

        self._moves_body_probe = probe

    def _track_pose_freeze(self, task_id: str, body: str) -> None:
        """Start the freeze clock when the SLAM pose repeats across samples."""

        pose = _slam_pose(body)
        if pose is None:
            # Without a readable pose there is no freeze evidence either way.
            self._last_pose.pop(task_id, None)
            self._pose_frozen_since.pop(task_id, None)
            return
        if pose != self._last_pose.get(task_id):
            self._last_pose[task_id] = pose
            self._pose_frozen_since.pop(task_id, None)
            return
        if task_id not in self._pose_frozen_since:
            self._pose_frozen_since[task_id] = time.monotonic()

    def _tool_moves_body(self, name: str) -> bool:
        probe = self._moves_body_probe
        if not callable(probe):
            return False
        try:
            return bool(probe(name))
        except Exception:
            return False

    def _reason_still_active(self, reason: str) -> bool:
        probe = self._suspend_reason_probe
        if not callable(probe):
            return False
        try:
            return bool(probe(reason))
        except Exception:
            return False

    def _touch_progress(self, task_id: str) -> None:
        self._progress_at[task_id] = time.monotonic()

    def _arm_suspend_recheck(self, task_id: str, message: str, now: float | None = None) -> None:
        reason = _suspend_reason(message)
        if not reason:
            self._suspend_due.pop(task_id, None)
            self._suspend_reason.pop(task_id, None)
            return
        self._suspend_due[task_id] = (now if now is not None else time.monotonic()) + _SUSPEND_RECHECK_SEC
        self._suspend_reason[task_id] = reason

    async def prune_terminal(self) -> tuple[str, ...]:
        """Drop terminal tasks past the retention window; keep the newest few.

        Removal is not a state transition, so listeners are not notified; the
        board snapshot that consumers already poll stops including the task.
        Returns the removed task ids so callers can reclaim per-task state.
        """

        async with self._lock:
            terminal = [
                task_id for task_id, task in self._tasks.items()
                if task.state in TERMINAL_TASK_STATES
            ]
            if not terminal:
                return ()
            def sort_key(task_id: str) -> tuple[int, int]:
                return (self._finished_at.get(task_id, 0), self._order.get(task_id, 0))
            keep = set(sorted(terminal, key=sort_key)[-self._terminal_keep:]) if self._terminal_keep else set()
            cutoff = int(time.time() * 1000) - self._terminal_retention_ms
            removed = [
                task_id for task_id in terminal
                if task_id not in keep
                and self._finished_at.get(task_id, 0) <= cutoff
            ]
            for task_id in removed:
                self._tasks.pop(task_id, None)
                self._notes.pop(task_id, None)
                self._order.pop(task_id, None)
                self._elapsed_ms.pop(task_id, None)
                self._running_since.pop(task_id, None)
                self._state_order.pop(task_id, None)
                self._created_at.pop(task_id, None)
                self._finished_at.pop(task_id, None)
                self._last_pose.pop(task_id, None)
                self._pose_frozen_since.pop(task_id, None)
            if removed:
                self._schedule_persist()
                self._revision += 1
                async with self._condition:
                    self._condition.notify_all()
            return tuple(removed)

    async def wait_for_change(self, revision: int) -> int:
        async with self._condition:
            await self._condition.wait_for(lambda: self._revision > revision)
            return self._revision

    async def _replace(self, task: Task, **changes: Any) -> Task:
        async with self._lock:
            current = self._require(task.id)
            updated = current.model_copy(update=changes)
            # model_copy deliberately skips validation in Pydantic v2.
            updated = Task.model_validate(updated.model_dump())
            self._tasks[task.id] = updated
            await self._changed(updated)
            return updated

    def _require(self, task_id: str) -> Task:
        task = self.get(task_id)
        if task is None:
            raise TaskStateError(f"Unknown task: {task_id}")
        return task

    def _update_timing(
        self,
        task_id: str,
        *,
        previous: TaskState,
        current: TaskState,
        message: str = "",
        pause_reason: TaskPauseReason | None = None,
    ) -> None:
        now = time.monotonic()
        if previous == "running":
            started = self._running_since.pop(task_id, None)
            if started is not None:
                self._elapsed_ms[task_id] = self._elapsed_ms.get(task_id, 0) + max(
                    0,
                    round((now - started) * 1000),
                )
        if current == "running":
            self._running_since[task_id] = now
            self._touch_progress(task_id)
        if current == "paused" and pause_reason == "blocked":
            self._arm_suspend_recheck(task_id, message)
        elif previous == "paused":
            self._suspend_due.pop(task_id, None)
            self._suspend_reason.pop(task_id, None)
        if current in TERMINAL_TASK_STATES:
            self._finished_at[task_id] = int(time.time() * 1000)
        else:
            self._finished_at.pop(task_id, None)

    async def _changed(self, task: Task) -> None:
        # Listeners wake before the projection hits disk: persistence is a
        # debounced background write, never a step in the notify chain.
        self._schedule_persist()
        self._revision += 1
        async with self._condition:
            self._condition.notify_all()
        for listener in tuple(self._listeners):
            try:
                result = listener(task)
                if asyncio.iscoroutine(result):
                    listener_task = asyncio.create_task(result)
                    listener_task.add_done_callback(_retrieve_listener_exception)
            except Exception:
                continue

    def _schedule_persist(self) -> None:
        """Coalesce board writes: bursts of changes merge into one write
        once the debounce window passes."""

        if self._path is None:
            return
        if self._persist_pending is None or self._persist_pending.done():
            self._persist_pending = asyncio.create_task(self._debounced_persist())

    async def _debounced_persist(self) -> None:
        try:
            await asyncio.sleep(self._PERSIST_DEBOUNCE_SEC)
            await asyncio.to_thread(self._persist)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Task projection persist failed without affecting Runtime: %s: %s",
                type(exc).__name__,
                str(exc)[:300],
            )

    async def flush(self) -> None:
        """Persist now, replacing any pending debounced write (shutdown path)."""

        pending = self._persist_pending
        self._persist_pending = None
        if pending is not None and not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            await asyncio.to_thread(self._persist)

    def _load(
        self,
    ) -> tuple[dict[str, Task], dict[str, int], dict[str, int], dict[str, int], dict[str, tuple[TaskNote, ...]]]:
        if self._path is None or not self._path.exists():
            return {}, {}, {}, {}, {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            tasks: dict[str, Task] = {}
            terminal_ids: list[str] = []
            recovered_running: list[str] = []
            for item in raw.get("tasks", []) if isinstance(raw, dict) else []:
                item = dict(item)
                if item.get("state") == "suspended":
                    item.update(state="paused", pause_reason="blocked")
                elif item.get("state") == "paused":
                    item["pause_reason"] = item.get("pause_reason") or "user_requested"
                task = Task.model_validate(item)
                if task.state == "running":
                    restart_note = "Runtime 重启，等待恢复执行"
                    progress_limit = 4_000 - len(restart_note) - 1
                    progress = task.message[:progress_limit].rstrip("；")
                    message = f"{progress}；{restart_note}" if progress else restart_note
                    task = Task.model_validate(
                        task.model_copy(
                            update={"state": "paused", "pause_reason": "blocked", "message": message}
                        ).model_dump()
                    )
                    recovered_running.append(task.id)
                tasks[task.id] = task
                if task.state in TERMINAL_TASK_STATES:
                    terminal_ids.append(task.id)
            # Use the same retention window on reload as during housekeeping;
            # fresh results must not disappear just because Runtime restarted.
            finished_at = _sanitize_ms_map(raw.get("finished_at"), tasks)
            keep = set(terminal_ids[-self._terminal_keep:]) if self._terminal_keep else set()
            cutoff = int(time.time() * 1000) - self._terminal_retention_ms
            for task_id in terminal_ids:
                if task_id not in keep and finished_at.get(task_id, 0) <= cutoff:
                    tasks.pop(task_id, None)
            state_order = _sanitize_order_map(raw.get("state_order"), tasks)
            next_state_order = max(state_order.values(), default=-1) + 1
            for task_id in recovered_running:
                if task_id in tasks:
                    state_order[task_id] = next_state_order
                    next_state_order += 1
            notes = {}
            raw_notes = raw.get("notes", {})
            for task_id, items in raw_notes.items() if isinstance(raw_notes, dict) else ():
                if task_id not in tasks or not isinstance(items, list):
                    continue
                valid = []
                size = 0
                for item in items:
                    try:
                        note = TaskNote.model_validate(item)
                    except (ValueError, TypeError):
                        continue
                    if not note.text.strip() or any(old.text == note.text for old in valid):
                        continue
                    if len(valid) >= MAX_TASK_NOTES or size + len(note.text) > MAX_TASK_NOTES_CHARS:
                        break
                    valid.append(note)
                    size += len(note.text)
                if valid:
                    notes[task_id] = tuple(valid)
            return (
                tasks,
                _sanitize_ms_map(raw.get("created_at"), tasks),
                _sanitize_ms_map(raw.get("finished_at"), tasks),
                state_order,
                notes,
            )
        except Exception:
            # A broken task projection must not prevent the agent from booting.
            # Keep the file untouched for diagnosis and start with an empty board.
            return {}, {}, {}, {}, {}

    def _persist(self) -> None:
        assert self._path is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._path.with_name(f".{self._path.name}.{uuid4().hex}.tmp")
        payload = {
            "tasks": [task.model_dump(mode="json") for task in self.snapshot()],
            "created_at": self._created_at,
            "finished_at": self._finished_at,
            "state_order": self._state_order,
            "notes": {task_id: [note.model_dump(mode="json") for note in notes]
                      for task_id, notes in dict(self._notes).items()},
        }
        try:
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, self._path)
        finally:
            if temp.exists():
                temp.unlink()


def _sanitize_ms_map(value: object, tasks: dict[str, Task]) -> dict[str, int]:
    """Keep only positive wall-clock stamps for tasks that still exist."""

    if not isinstance(value, dict):
        return {}
    result: dict[str, int] = {}
    for key, item in value.items():
        task_id = str(key)
        if task_id not in tasks:
            continue
        try:
            ms = int(item)
        except (TypeError, ValueError):
            continue
        if ms > 0:
            result[task_id] = ms
    return result


def _sanitize_order_map(value: object, tasks: dict[str, Task]) -> dict[str, int]:
    """Keep persisted non-negative transition order for tasks that still exist."""

    if not isinstance(value, dict):
        return {}
    result: dict[str, int] = {}
    for key, item in value.items():
        task_id = str(key)
        if task_id not in tasks:
            continue
        try:
            order = int(item)
        except (TypeError, ValueError):
            continue
        if order >= 0:
            result[task_id] = order
    return result


def _retrieve_listener_exception(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass
