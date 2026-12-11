# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import asyncio
import logging
import time
from typing import Any, Literal
from main_agent.contracts import BrainInput
from main_agent.tools import InvocationContext
from main_agent.runtime.content.memory.timeline import RuntimeEvent
from main_agent.runtime.content.work.clock import wait_seconds

from main_agent.runtime.recording import now_ms

logger = logging.getLogger(__name__)


class RuntimeTimers:
    """Timers responsibilities composed by AgentRuntime."""

    async def _todo_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self._todo_review_interval_sec)
            if self._closed:
                return
            self.event_publish("todo.inspect", {}, context=InvocationContext(
                scope="todo", session_id=self.dispatch.session_id))

    def _offer_review(self, source: BrainInput) -> None:
        event = RuntimeEvent(kind="review_requested", timestamp_ms=source.timestamp_ms,
            session_id=source.session_id, ref=source.input_id,
            data={"review": source.metadata.get("runtime_review", {})})
        if not self.interaction.event_allowed("scheduling.review", event):
            return
        event = self.publish("scheduling.review", event)
        if not self._reminder_event_routed(event):
            self.interaction.offer_runtime_review(source)

    def _review_busy(self) -> bool:
        interaction = self.dispatch.snapshot()
        state = self.state.snapshot()
        return bool(
            (interaction.get("decision_active") and not interaction.get("ordinary_visual_active"))
            or interaction.get("queued_non_visual_turns", interaction.get("queued_turns"))
            or interaction.get("queued_reminder_turns")
            or interaction.get("review_floor_held") or interaction.get("input_routing_active")
            or state.user_speaking
            or ((self.output_state.speaking_busy or state.agent_speaking)
                and not interaction.get("ordinary_visual_output_active"))
        )

    def _review_checks(self) -> list[dict[str, Any]]:
        checks: list[dict[str, Any]] = [{"domain": "visual"}]
        for task in self.task_board.snapshot():
            if (task.state not in {"completed", "failed", "cancelled"}
                    and not (task.state == "paused" and task.pause_reason == "user_requested")):
                checks.append({"domain": "task", "id": task.id, "state": task.state,
                               "pause_reason": task.pause_reason})
        if self.missions is not None:
            for mission in self.missions.actionable():
                checks.append({"domain": "mission", "id": mission.id, "state": mission.status})
        for issue in self.state.snapshot().issues:
            if issue.active:
                checks.append({"domain": "state", "id": issue.key, "state": issue.status})
        if self.deferred is not None and len(self.deferred):
            checks.append({"domain": "recall", "count": len(self.deferred)})
        return checks

    def _review_cadence(self) -> Literal["idle", "mission", "task"]:
        if any(task.state not in {"completed", "failed", "cancelled"}
               and not (task.state == "paused" and task.pause_reason == "user_requested")
               for task in self.task_board.snapshot()):
            return "task"
        if self.missions is not None and self.missions.actionable():
            return "mission"
        return "idle"

    def _review_event_details(self, cause: str) -> dict[str, Any]:
        if not cause.startswith(("task_review:", "task_execution:")):
            return {}
        task_id = cause.split(":", 2)[1]
        task = self.task_board.get(task_id)
        return {"task_id": task_id, "task_name": task.content if task is not None else ""}

    def _review_cause_valid(self, cause: str) -> bool:
        if cause.startswith("reminder_review:") and self.reminders is not None:
            occurrence = next((row for row in self.reminders.pending()
                               if row.id == cause.partition(":")[2]), None)
            return occurrence is not None and self._reminder_enabled(occurrence)
        if cause.startswith("state_review:"):
            _, key, transition = cause.split(":", 2)
            issue = next((row for row in self.state.snapshot().issues if row.key == key), None)
            return issue is None or issue.status == transition
        return True

    def _review_frame_refs(self, session_id: str, anchor: int) -> list[str]:
        if self.state.snapshot().visual_available is False:
            return []
        frames = self.observations.visual_batch(
            anchor_timestamp_ms=anchor, session_id=session_id,
            count=self._review_visual_frames,
            max_age_ms=self._review_visual_max_age_ms,
        )
        return [frame.image.id for frame in frames if frame.image is not None]

    def _reminder_enabled(self, occurrence) -> bool:
        reminder = self.reminders.get(occurrence.reminder_id) if self.reminders is not None else None
        return reminder is not None and self._reminder_record_enabled(reminder)

    def _reminder_record_enabled(self, reminder) -> bool:
        if reminder is None or reminder.status != "active":
            return False
        if not reminder.mission_id:
            return True
        return self.missions is not None and any(
            row.id == reminder.mission_id for row in self.missions.actionable())

    def _reminder_event_routed(self, event) -> bool:
        return False  # Conditions never replace normal subscriber wakes.

    async def _reminder_loop(self) -> None:
        """Durable timed inputs; conditions enter normal subscriber context."""
        assert self.reminders is not None
        while not self._closed:
            try:
                self.reminders.changed.clear()
                for occurrence in self.reminders.pending():
                    if self._reminder_enabled(occurrence):
                        self.interaction.offer_reminder_review(occurrence)
                claimed = await self.reminders.claim_due()
                if claimed:
                    continue
                if self.reminders.changed.is_set():
                    continue
                next_due = self.reminders.next_due_ms()
                timeout = wait_seconds(next_due)
                await asyncio.wait_for(self.reminders.changed.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Reminder wake failed; retrying: %s: %s", type(exc).__name__, str(exc)[:300])
                await asyncio.sleep(5)

    async def _stall_watch_loop(self) -> None:
        """Fail a tool that makes no progress for 2 minutes, and recheck suspensions."""

        while not self._closed:
            await asyncio.sleep(5)
            try:
                stalled = await self.task_board.enforce_stalls()
                for task in stalled:
                    self.control.cancel(InvocationContext(
                        scope="task",
                        task_id=task.id,
                        session_id=str(task.session_id or "default"),
                    ))
                if stalled:
                    self.observability.emit("tasks_stalled", data={
                        "task_ids": [task.id for task in stalled],
                        "states": [task.state for task in stalled],
                        "messages": [task.message for task in stalled],
                    })
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Task stall watch failed without affecting Runtime: %s: %s",
                    type(exc).__name__,
                    str(exc)[:300],
                )

    async def _housekeeping_loop(self) -> None:
        """Compact terminal tasks and their result streams on a slow tick."""
        while not self._closed:
            await asyncio.sleep(self._housekeeping_interval)
            try:
                expired = await self.task_board.enforce_freshness()
                for task in expired:
                    # Scheduler cancels the runner on this external failed
                    # transition, including context/model/frame waits. Keep
                    # scope cancellation as an idempotent tool cleanup fallback.
                    self.control.cancel(InvocationContext(
                        scope="task",
                        task_id=task.id,
                        session_id=str(task.session_id or "default"),
                    ))
                if expired:
                    self.observability.emit("tasks_expired", data={
                        "task_ids": [task.id for task in expired],
                        "messages": [task.message for task in expired],
                    })
                removed = await self.task_board.prune_terminal()
                for task_id in removed:
                    self._last_task_states.pop(task_id, None)
                    self._last_task_signatures.pop(task_id, None)
                    self._last_execution_phases.pop(task_id, None)
                    self.subscriptions.forget_task(task_id)
                    self.control.drop_results("task", task_id=task_id)
                    if self.task_frames is not None:
                        self.task_frames.drop(task_id)
                    if self.task_inputs is not None:
                        self.task_inputs.drop(task_id)
                if removed:
                    self.observability.emit("tasks_pruned", data={"task_ids": list(removed)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Task housekeeping failed without affecting Runtime: %s: %s",
                    type(exc).__name__,
                    str(exc)[:300],
                )

    async def _visual_watchdog_loop(self) -> None:
        """Project each missing-frame transition into operational state once."""

        tick = min(1.0, self._visual_frame_timeout)
        while not self._closed:
            await asyncio.sleep(tick)
            now = time.monotonic()
            baseline = self._last_visual_frame_at or self._visual_watch_started_at
            if now - baseline < self._visual_frame_timeout:
                continue
            if self.state.mark_visual_unavailable(now_ms()):
                self.report_state(
                    key="visual",
                    status="degraded",
                    reason="frame_timeout",
                    message=(
                        f"连续 {self._visual_frame_timeout:g} 秒没有收到新画面，"
                        "当前无法观察现场"
                    ),
                    severity="warning",
                    active=True,
                )
