# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Explicit subscriptions for the existing owners; no Memory implementation changes.

New owners use Runtime's public registration and event APIs directly. These
bindings select the existing application's reactions and its reliable Memory
receipt consumer; disabling them does not disable storage or event routing.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable

from main_agent.contracts import BrainInput
from main_agent.tools import InvocationContext
from main_agent.runtime.content.memory.timeline import RuntimeEvent
from main_agent.runtime.recording import now_ms
from main_agent.runtime.scheduling.review import execution_action

logger = logging.getLogger(__name__)


class OwnerSubscriptions:
    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self._memory_notifications: set[tuple[str, int]] = set()
        self._object_task_windows: dict[str, str] = {}
        self._subscriptions = (
            runtime.subscribe("runtime.issue", callback=self._state_event),
            runtime.subscribe("device.state_changed", callback=self._state_event),
            runtime.subscribe("task.state_changed", callback=self._task_event),
        )
        # This transport hook is awaited before acknowledging the physical tool
        # receipt, so a correction is checked before its next dependent action.
        runtime.control.set_event_sink(self.control_event)

    def close(self) -> None:
        for subscription in self._subscriptions:
            subscription.close()
        self.runtime.control.set_event_sink(self.runtime.record_control_event)



    def _state_event(self, event: RuntimeEvent) -> None:
        if self.runtime._reminder_event_routed(event):
            return
        if not self.runtime.interaction.event_allowed(event.kind, event):
            return
        issue = event.data.get("issue")
        if issue is None:
            return
        if issue.key == "asr" and issue.already_announced:
            return
        offer = getattr(self.runtime.interaction, "offer_state_review", None)
        if callable(offer):
            offer(issue.key, issue.status, front=issue.severity == "critical")

    def _task_event(self, event: RuntimeEvent) -> None:
        task = self.runtime.task_board.get(event.ref)
        if task is not None:
            self._record_object_task(task)




    def observe_input(self, observation, frames, *, annotation=False) -> None:
        method = "observe_visual_annotation" if annotation else "observe_input"
        observe = getattr(self.runtime.memory, method, None)
        if callable(observe):
            observe(observation, frames)

    def submit_segment(self, segment) -> None:
        submit = getattr(self.runtime.memory, "submit_segment", None)
        if callable(submit):
            try:
                submit(segment)
            except Exception:
                logger.exception("Memory segment submission failed")

    async def control_event(self, payload: dict[str, Any]) -> None:
        call, result = payload.get("call"), payload.get("result")
        if (payload.get("kind") == "tool_completed" and payload.get("scope") == "interaction"
                and getattr(call, "name", "") == "reminder_resolve"
                and getattr(result, "status", "") == "completed"
                and isinstance(result.content, dict) and result.content.get("outcome") == "pending"
                and result.content.get("recorded")):
            # Preserve the receipt even if a later sibling tool is cancelled.
            self.runtime.interaction._turn_condition_resolutions.append(result.content)
        arguments = getattr(call, "arguments", {})
        content = getattr(result, "content", None)
        if (payload.get("kind") == "tool_completed" and getattr(call, "name", "") == "object_memory"
                and arguments.get("action") == "correct" and getattr(result, "status", "") == "completed"
                and isinstance(content, dict) and content.get("persisted")):
            await self._apply_object_correction(content)
        kind = str(payload.get("kind") or "control")
        task_id = str(arguments.get("task_id") or payload.get("task_id") or "")
        task = self.runtime.task_board.get(task_id) if task_id else None
        if (kind == "tool_started" and payload.get("scope") == "task"
                and task is not None and task.state == "running" and getattr(call, "id", "")
                and (spec := self.runtime.control._tools.registry.resolve("task", call.name)) is not None
                and spec.implemented
                and call.name not in {"catalog_list", "subscription_update", "event_register", "event_publish", "skill_search", "skill_load", "memory_search", "take_note", "task_pause", "task_complete",
                                      "task_fail", "task_report"}):
            source = BrainInput(input_id="execution:" + call.id, session_id=task.session_id,
                embodiment_id="runtime", timestamp_ms=int(payload.get("timestamp_ms") or now_ms()),
                trigger="manual", text=None, image=None, audio=None,
                metadata={"system_origin": True, "review_event": {
                    "task_id": task.id, "task_name": task.content, "call_id": call.id,
                    "tool": call.name, "arguments": dict(call.arguments),
                    "action": execution_action(call.name, call.arguments),
                    "started_at_ms": int(payload.get("timestamp_ms") or now_ms()),
                }})
            if self.runtime.interaction.event_allowed("task.execution_changed", RuntimeEvent(
                    "task_execution", source.timestamp_ms, task.session_id, task.id, source.metadata["review_event"])):
                self.runtime.reviews.request("task_execution:" + task.id, source)
        await self.runtime.record_control_event(payload)

    def memory_event(self, payload: dict[str, Any]) -> bool | Awaitable[bool]:
        if self.runtime._closed:
            return False
        corrections = [operation for operation in payload.get("operations") or ()
                       if isinstance(operation, dict) and operation.get("action") == "correct"
                       and operation.get("persisted")]
        if corrections:
            # The request worker awaits this sink before offering/acknowledging
            # its durable receipt. A partial request can still contain a
            # successful correction that invalidates an executing task.
            return self._record_corrected_memory_result(payload, corrections)
        return self._notify_memory_result(payload)

    async def _record_corrected_memory_result(self, payload: dict, corrections: list[dict]) -> bool:
        key = (str(payload.get("request_id") or ""), int(payload.get("revision") or 0))
        if self.runtime._closed or not key[0]:
            return False
        if key in self._memory_notifications:
            return True
        for correction in corrections:
            await self._apply_object_correction(correction)
        return False if self.runtime._closed else self._notify_memory_result(payload)

    def _notify_memory_result(self, payload: dict[str, Any]) -> bool:
        request_id = str(payload.get("request_id") or "")
        key = (request_id, int(payload.get("revision") or 0))
        if not request_id:
            return False
        if key in self._memory_notifications:
            return True
        notify = getattr(self.runtime.interaction, "notify_memory_result", None)
        if not callable(notify) or notify(dict(payload)) is False:
            return False
        self._memory_notifications.add(key)
        self.runtime.append_event(RuntimeEvent(kind="memory_request_finished", timestamp_ms=now_ms(),
            session_id=str(payload.get("session_id") or "default"), ref=request_id,
            data=dict(payload)))
        return True

    async def _apply_object_correction(self, correction: dict) -> None:
        objects = getattr(self.runtime.memory, "objects", None)
        if objects is None:
            return
        for task in self.runtime.task_board.snapshot():
            refs = getattr(task, "memory_refs", ())
            # Already paused tasks cannot act on the old evidence;
            # resume validates their references. Receipt replay must not append
            # another correction or cancel an unrelated task.
            if not refs or task.state not in {"running", "queued"}:
                continue
            revision = getattr(task, "memory_revision", 0)
            try:
                valid = await asyncio.to_thread(objects.store.dependencies_valid, list(refs), revision)
            except Exception:
                valid = False
            current = self.runtime.task_board.get(task.id)
            if (current is None or current.state != task.state
                    or current.session_id != task.session_id
                    or tuple(current.memory_refs) != tuple(refs) or current.memory_revision != revision):
                continue
            if valid:
                continue
            task = current
            text = "物品/地点依据已失效或暂时无法确认，请重新查询后更新任务目标。"
            if self.runtime.task_inputs is not None:
                await self.runtime.execute("task_manage", {"task_id": task.id,
                    "action": "supplement", "content": text, "interrupt": False},
                    context=InvocationContext(scope="interaction", session_id=task.session_id))
            if task.state == "running":
                self.runtime.control.cancel(InvocationContext(scope="task", task_id=task.id, session_id=task.session_id))
            await self.runtime.task_board.transition(task.id, "paused", pause_reason="blocked", message=text)

    def _record_object_task(self, task: Any) -> None:
        """Object visits subscribe independently of the parent's task history."""
        objects = getattr(self.runtime.memory, "objects", None)
        if objects is not None and callable(getattr(objects, "begin_window", None)):
            if task.state == "running" and task.id not in self._object_task_windows:
                self._object_task_windows[task.id] = objects.begin_window(task_id=task.id, session_id=task.session_id)
            elif task.state in {"paused", "cancelled", "failed", "completed"}:
                window_id = self._object_task_windows.pop(task.id, "")
                if window_id:
                    objects.end_window(window_id, interrupted=task.state != "completed")
