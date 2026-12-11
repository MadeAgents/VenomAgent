# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Interaction's shared execution slot and bounded wake queues.

Semantic gating stays in Interaction Brain. Runtime owns the queue mechanics,
priority/coalescing rules and the live coroutine handle observed by ingress.
"""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any
from main_agent.contracts import BrainInput
from main_agent.perception.person_events import PERSON_EVENT_TYPES
from main_agent.tools import InvocationContext
from main_agent.runtime.scheduling.review import cause_priority, primary_cause, protected_cause, review_causes, review_data


class InteractionDispatch:
    def __init__(self, observability, *, session_id="default", emit_drop=None, defer=None, cancel=None):
        self.observability = observability
        self.session_id = str(session_id or "default")
        self.emit_drop = emit_drop or (lambda *args: None)
        self.defer = defer or (lambda *args: None)
        self.users = deque()
        self.environment = deque()
        self.reminders = deque()
        self.wake = asyncio.Event()
        self.active: asyncio.Task[None] | None = None
        self.scheduling_type = ""
        self.source = None
        self.reason = ""
        self.dispatched_reason = ""
        self.turn_id = ""
        self.input_routing = False
        self.report_settling = False
        self.reminder_output_protected = False
        self.last_spoken_reason = ""
        self.proactive_enabled = True
        self.changed = lambda kind, source=None, reason="": None
        self.output_origin = lambda: ""
        self.cancel_execution = cancel or (lambda context: 0)
        self.interrupt_reason = ""
        self._closed = False
        self._running = False

    def discard_environment(self, predicate) -> int:
        kept = [item for item in self.environment if not predicate(*item)]
        count = len(self.environment) - len(kept)
        self.environment.clear()
        self.environment.extend(kept)
        if count:
            self.changed("discarded")
        return count

    def refresh_environment(self, prepare) -> None:
        refreshed = [item for source, reason in self.environment if (item := prepare(source, reason)) is not None]
        self.environment.clear()
        self.environment.extend(refreshed)

    def drain_users(self) -> tuple:
        pending = tuple(self.users)
        self.users.clear()
        return pending

    def enqueue_reminder(self, occurrence) -> None:
        self.reminders.append(occurrence)
        self.wake.set()
        self.changed("queued_reminder")

    def note_turn(self, turn_id: str, source: BrainInput | None, reason: str, scheduling_type: str) -> None:
        self.turn_id, self.source, self.reason, self.scheduling_type = turn_id, source, reason, scheduling_type

    def pop_pending(self, *, prepare, reminder) -> tuple[BrainInput | None, str] | None:
        """Select a lane; the brain validates the meaning and freshness of a wake."""
        self.wake.clear()
        while self.reminders:
            item = reminder(self.reminders.popleft())
            if item is not None:
                return item
        if self.users:
            item = self.users.popleft()
            self.changed("dequeued", *item)
            return item
        while self.environment:
            item = prepare(*self.pop_environment())
            if item is not None:
                return item
        return None

    async def run(self, execute: Callable[[BrainInput | None, str], Awaitable[None]], *, prepare, reminder) -> None:
        """Own the serial decision slot, including cancellation before execution starts."""
        if self._closed:
            return
        if self._running:
            raise RuntimeError("Interaction dispatch is already running")
        self._running = True
        try:
            while not self._closed:
                if self.reminder_output_protected or self.report_settling:
                    await asyncio.sleep(0.05)
                    continue
                item = self.pop_pending(prepare=prepare, reminder=reminder)
                if item is None:
                    await self.wake.wait()
                    continue
                source, reason = item
                self.interrupt_reason = ""
                task = asyncio.create_task(execute(source, reason), name="interaction-decision")
                self.started(task, source, reason)
                try:
                    await task
                except asyncio.CancelledError:
                    if self._closed or asyncio.current_task().cancelling():
                        raise
                    if _memory_result_key(source):
                        # Admission does not acknowledge a durable Memory receipt.
                        self.offer(source, reason)
                except Exception:
                    # The brain records its failed turn; the slot must keep serving.
                    pass
                finally:
                    self.finished()
        finally:
            self._running = False

    def interrupt(self, reason: str) -> bool:
        if self.active is None or self.active.done():
            return False
        self.interrupt_reason = str(reason or "priority_speech")
        self.observability.emit(
            "decision_interrupted", scope="interaction", turn_id=self.turn_id,
            session_id=self._session_id(self.source),
            data={"reason": self.interrupt_reason, "interaction_id": self.turn_id},
        )
        self.cancel_execution(InvocationContext(scope="interaction", session_id=self._session_id(self.source),
                                                turn_id=self.turn_id))
        self.active.cancel()
        return True

    async def close(self) -> None:
        self._closed = True
        self.wake.set()
        self.interrupt("runtime_closed")
        if self.active is not None:
            await asyncio.gather(self.active, return_exceptions=True)
        self.users.clear()
        self.environment.clear()
        self.reminders.clear()

    def pop_environment(self) -> tuple[BrainInput | None, str]:
        index = max(range(len(self.environment)), key=lambda index: _pending_priority(*self.environment[index]))
        item = self.environment[index]
        del self.environment[index]
        self.changed("dequeued", *item)
        return item

    def started(self, task: asyncio.Task[None], source: BrainInput | None, reason: str) -> None:
        self.active = task
        self.source = source
        self.dispatched_reason = reason
        self.changed("started", source, reason)

    def finished(self) -> None:
        self.active = None
        self.turn_id = ""
        self.dispatched_reason = ""
        self.reason = ""
        self.source = None
        self.scheduling_type = ""
        self.changed("finished")

    def _session_id(self, source):
        return source.session_id if source is not None else self.session_id

    def snapshot(self) -> dict[str, Any]:
        ordinary = self.active is not None and _is_ordinary_visual_reason(self.dispatched_reason or self.reason)
        return {
            "decision_active": self.active is not None,
            "decision_scheduling_type": self.scheduling_type,
            "ordinary_visual_active": ordinary,
            "ordinary_visual_output_active": _is_ordinary_visual_reason(self.last_spoken_reason)
                and self.output_origin() in {"", "interaction"}
                and not (self.report_settling or self.reminder_output_protected),
            "queued_non_visual_turns": len(self.users) + sum(not _is_ordinary_visual_reason(reason)
                                                            for _, reason in self.environment),
            "queued_turns": len(self.users) + len(self.environment),
            "queued_user_turns": len(self.users),
            "queued_reminder_turns": len(self.reminders),
            "review_floor_held": self.report_settling or self.reminder_output_protected
                or self.active is not None and not self.active.done() and _is_protected_review(self.reason, self.source),
            "input_routing_active": self.input_routing,
            "proactive_enabled": self.proactive_enabled,
        }

    def offer(self, source, reason, *, user=False, front=False, stale=False, busy=False) -> None:
        lane = self.users if user else self.environment
        item = (source, reason)
        if not user:
            ordinary_visual = _is_ordinary_visual_reason(reason)
            if stale:
                self.emit_drop(source, reason, reason, "env", len(lane))
                return
            if ordinary_visual and busy:
                # Samples already entered Runtime's rolling buffer. Drop this
                # wake even when the active/queued work is another pixel turn.
                self.emit_drop(source, "ordinary_visual_busy", reason, "env", len(lane))
                return
            if not ordinary_visual:
                # Higher-value wakes absorb a queued ambient visual refresh;
                # its frame remains available through Runtime's visual window.
                kept = [
                    pending for pending in lane
                    if not _is_ordinary_visual_reason(pending[1])
                ]
                if len(kept) != len(lane):
                    lane.clear()
                    lane.extend(kept)

            coalesce_key = _pending_coalesce_key(source, reason)
            if coalesce_key:
                for index, pending in enumerate(lane):
                    if _pending_coalesce_key(*pending) != coalesce_key:
                        continue
                    if coalesce_key.startswith("person:"):
                        merged = {event["id"]: event for event in _person_events(pending[0])}
                        merged.update({event["id"]: event for event in _person_events(source)})
                        stages = {"face_appeared": 0, "face_identity_candidate": 1, "face_identity_confirmed": 2}
                        events = sorted(merged.values(), key=lambda event: (
                            event.get("timestamp_ms", 0), stages.get(event.get("type"), 0)))
                        latest_source = source if source.timestamp_ms >= pending[0].timestamp_ms else pending[0]
                        source = replace(latest_source, metadata={**latest_source.metadata,
                            "person_events": events, "frame_change_reason": events[-1]["type"],
                            "visual_event_id": "|".join(sorted(merged))})
                        lane[index] = (source, _visual_wake_reason(source))
                    elif coalesce_key == "review:ordinary":
                        data = review_data(source)
                        causes = list(dict.fromkeys((*review_causes(pending[0]), *review_causes(source))))
                        source = replace(source, metadata={**source.metadata,
                            "runtime_review": {**data, "causes": causes[-64:]}})
                        lane[index] = (source, reason)
                    elif _pending_priority(source, reason) >= _pending_priority(*pending):
                        lane[index] = item
                    self.observability.emit(
                        "interaction_queue_coalesced",
                        scope="interaction",
                        session_id=self._session_id(source),
                        data={
                            "reason": reason,
                            "dropped": pending[1],
                            "count": 1,
                            "lane": "env",
                            "queue_size": len(lane),
                        },
                    )
                    self.wake.set()
                    self.changed("coalesced", source, reason)
                    return

        limit = 4 if user else 32
        # Accepted memory receipts and their tool continuations remain queued
        # until consumption. Ordinary environment traffic cannot evict them.
        while len(lane) >= limit and not (not user and _memory_result_key(source)):
            if user:
                dropped = lane.popleft()
            else:
                priorities = [(index, _pending_priority(*pending)) for index, pending in enumerate(lane)
                              if not _memory_result_key(pending[0])
                              and not _is_protected_review(pending[1], pending[0])]
                if not priorities:
                    self.emit_drop(source, reason, reason, "env", len(lane))
                    return
                drop_index, lowest = min(priorities, key=lambda value: value[1])
                incoming = _pending_priority(source, reason)
                if incoming <= lowest:
                    self.emit_drop(source, reason, reason, "env", len(lane))
                    return
                dropped = lane[drop_index]
                del lane[drop_index]
            self.emit_drop(
                source,
                reason,
                dropped[1],
                "user" if user else "env",
                len(lane),
            )
            if user:
                # The record-everything rule holds at the lane cap too: a
                # displaced user item parks on the deferred board instead of
                # vanishing with only an event.
                self.defer(dropped[0], "queue_coalesced")
        if user and front:
            lane.appendleft((source, reason))
        else:
            lane.append(item)
        self.wake.set()
        self.changed("queued", source, reason)


def _frame_trigger_metadata(observation: BrainInput | None) -> dict[str, Any]:
    if observation is None:
        return {}
    return {**(observation.image.metadata if observation.image is not None else {}),
            **observation.metadata}


def _visual_wake_reason(observation: BrainInput) -> str:
    metadata = _frame_trigger_metadata(observation)
    change = str(metadata.get("frame_change_reason") or "").strip()
    if change in PERSON_EVENT_TYPES or change.startswith("visual_event:"):
        return f"visual_frame:event:{change}"
    if metadata.get("visual_event_id"):
        return f"visual_frame:event:{metadata['visual_event_id']}"
    return "visual_frame"


def _is_visual_reason(reason: str) -> bool:
    return reason == "visual_frame" or reason.startswith("visual_frame:")


def _is_event_visual_reason(reason: str) -> bool:
    return reason.startswith("visual_frame:event:")


def _is_ordinary_visual_reason(reason: str) -> bool:
    return _is_visual_reason(reason) and not _is_event_visual_reason(reason)


def _is_protected_review(reason: str, source: BrainInput | None = None) -> bool:
    """Whether this env wake is a task-outcome report the user must hear
    through: terminal reviews (completed/failed) and the paused wake.
    Routine progress/running reviews stay preemptible."""

    return any(protected_cause(cause) for cause in review_causes(source, reason))


def _pending_priority(source: BrainInput | None, reason: str) -> int:
    if review_data(source):
        return max((cause_priority(cause) for cause in review_causes(source)), default=10)
    if reason.startswith("state_review:"):
        return 80
    if _is_event_visual_reason(reason):
        return 70
    if reason == "recall_review":
        return 60
    if reason.startswith("task_review:"):
        cause = reason.split(":", 2)[2] if reason.count(":") >= 2 else ""
        if cause.startswith(("terminal:", "plan_step_failed:", "plan_finished:")):
            return 55
        if cause in {"running_idle", "paused_idle"}:
            return 30
        return 50
    if reason == "mission_review:changed":
        return 45
    if reason.startswith("mission_review"):
        return 20
    if _is_ordinary_visual_reason(reason):
        return 0
    return 40


def _memory_result_key(source: BrainInput | None) -> tuple[str, int] | None:
    if source is not None and source.metadata.get("memory_result"):
        request_id = str(source.metadata.get("memory_request_id") or "")
        if request_id:
            return request_id, int(source.metadata.get("memory_request_revision") or 0)
    return None


def _pending_coalesce_key(source: BrainInput | None, reason: str) -> str:
    events = _person_events(source)
    if events:
        encounters = sorted({f"{event.get('source_id', '')}:{event.get('encounter_id', '')}" for event in events})
        return f"person:{source.session_id}:" + "|".join(encounters)
    if key := _memory_result_key(source):
        return f"memory_result:{key[0]}:{key[1]}"
    if data := review_data(source):
        causes = review_causes(source)
        if data.get("mode") == "heartbeat":
            return "review:heartbeat"
        if any(protected_cause(cause) for cause in causes):
            return "review:protected:" + primary_cause(source, reason)
        if "tool_results_ready" in causes:
            return "review:continuation:" + source.input_id
        return "review:ordinary"
    if reason.startswith("state_review:"):
        parts = reason.split(":", 2)
        return f"state:{parts[1]}" if len(parts) >= 2 else "state:runtime"
    if reason.startswith(("task_review:", "task_execution:")):
        parts = reason.split(":", 2)
        return f"task:{parts[1]}" if len(parts) >= 2 else "task:unknown"
    if reason.startswith("mission_review"):
        return "mission:global"
    if reason == "recall_review":
        return "recall:global"
    if _is_event_visual_reason(reason):
        image = source.image if source is not None else None
        metadata = {**(getattr(image, "metadata", {}) if image is not None else {}),
                    **(source.metadata if source is not None else {})}
        event_id = str(metadata.get("visual_event_id") or "").strip()
        if event_id:
            return f"visual_event:{event_id}"
        # Without an explicit semantic event id, each evidence frame is a
        # distinct event and must not be overwritten by an ambient refresh.
        frame_id = str(getattr(image, "id", "") or "").strip()
        return f"visual_event:{frame_id}" if frame_id else ""
    if _is_ordinary_visual_reason(reason):
        return "visual:latest"
    return ""


def _person_events(source: BrainInput | None) -> list[dict[str, Any]]:
    if source is None or source.trigger != "frame" or review_data(source):
        return []
    return [event for event in source.metadata.get("person_events", ())
            if isinstance(event, dict) and event.get("id")]
