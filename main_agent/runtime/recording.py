# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import asyncio
import inspect
import time
from dataclasses import replace
from typing import Any, Awaitable
from main_agent.contracts import BrainInput, VisualFrameInput
from main_agent.tools import InvocationContext, ToolResult
from main_agent.contracts.output import split_speech_text
from utils.serialization import to_jsonable
from main_agent.runtime.content.work.plans import Plan
from main_agent.runtime.content.memory.timeline import RuntimeEvent, RuntimeSegment, RuntimeSummary


class RuntimeRecording:
    """Recording responsibilities composed by AgentRuntime."""

    async def record_control_event(self, payload: dict[str, Any]) -> None:
        call = payload.get("call")
        result = payload.get("result")
        data = {
            "scope": payload.get("scope"),
            "task_id": payload.get("task_id"),
            "turn_id": str(payload.get("turn_id") or ""),
            "text": payload.get("text"),
            "tool_name": getattr(call, "name", "") or getattr(result, "tool_name", ""),
            "call_id": getattr(call, "id", "") or getattr(result, "call_id", ""),
            "arguments": dict(getattr(call, "arguments", {}) or {}),
            "status": getattr(result, "status", ""),
            "content": getattr(result, "content", ""),
            "duration_ms": payload.get("duration_ms"),
            "effect": payload.get("effect", "internal"),
            "late": bool(payload.get("late")),
            "details": getattr(result, "details", {}),
            "error": getattr(result, "error", ""),
        }
        # Freeze labels at event time; future renames/pruning must not erase
        # the subject of an asynchronous management action.
        arguments = data["arguments"]
        if getattr(call, "name", "") == "speak":
            text, append = split_speech_text(arguments.get("text"))
            data["arguments"] = arguments = {**arguments, "text": text}
            data["speech_mode"] = "append" if append else "interrupt"
        task_id = str(arguments.get("task_id") or payload.get("task_id") or "")
        task = self.task_board.get(task_id) if task_id else None
        if task is not None:
            data["task_name"] = task.content
        if self.missions is not None and arguments.get("mission_id"):
            state = self.mission_snapshot()
            for mission in getattr(state, "missions", ()):
                if mission.id == arguments["mission_id"]:
                    data["subject_name"] = mission.text
                    break
        kind = str(payload.get("kind") or "control")
        if getattr(call, "name", "") == "speak" and not payload.get("already_dispatched"):
            if kind == "tool_started":
                # Cut the old audio while its busy state still describes it.
                # Recording the incoming text first would clear that state.
                interrupt = getattr(self.output, "interrupt", None)
                if text and not append and not self.output_state.muted and self.output_state.speaking_busy and callable(interrupt):
                    value = interrupt("superseded_by_speak")
                    if inspect.isawaitable(value):
                        await value
                if not append:
                    self.speech.note_speak(text, str(payload.get("turn_id") or ""), str(getattr(call, "id", "")))
            elif kind == "tool_completed":
                self.speech.note_speak_result(str(getattr(result, "status", "") or ""), str(getattr(call, "id", "")))
                # The text-only tail does not emit a TTS lifecycle callback.
                # Observe its existing state without changing the tail timer.
                self.record_speech_state()
        if bool(payload.get("record_history", True)):
            self.append_event(RuntimeEvent(
                kind=kind,
                timestamp_ms=int(payload.get("timestamp_ms") or 0),
                session_id=str(payload.get("session_id") or "default"),
                ref=str(data["call_id"] or getattr(result, "id", "")),
                data=data,
            ))
        self.observability.emit(
            kind,
            scope=str(payload.get("scope") or "runtime"),  # type: ignore[arg-type]
            turn_id=str(payload.get("turn_id") or ""),
            task_id=str(payload.get("task_id") or ""),
            session_id=str(payload.get("session_id") or "default"),
            data=data,
        )

    async def _finalize_tool_result(self, call: Any, result: ToolResult, context: InvocationContext) -> ToolResult:
        if call.name != "task_create" or result.status != "completed" or not isinstance(result.content, dict):
            return result
        task_id = str(result.content.get("id") or "")
        if not task_id:
            return result
        submission = await self.scheduler.submission_result(task_id)
        task = self.task_board.get(task_id)
        content = {**result.content, **(task.model_dump(mode="json") if task is not None else {}),
                   "submission": submission}
        return replace(result, content=content)

    def _memory_changed(self, reason: str, *, session_id: str = "") -> None:
        invalidate = getattr(getattr(self, "views", None), "invalidate_memory", None)
        if callable(invalidate):
            invalidate(reason, session_id=session_id)

    def commit_summary(self, summary: RuntimeSummary) -> None:
        previous = next((item for item in self.timeline.summaries()
                         if item.segment_id == summary.segment_id), None)
        self.timeline.commit_summary(summary)
        if previous != summary:
            self._memory_changed("summary_committed", session_id=summary.session_id)
        if not self._closed:
            if previous != summary:
                self.publish("memory.changed", RuntimeEvent(kind="summary_committed", timestamp_ms=now_ms(),
                    session_id=summary.session_id, ref=summary.segment_id,
                    data={"summary_id": summary.segment_id, "revision": summary.refs.get("revision")}))
        self.observability.summary_committed(summary)
        self._submit_ready_segment(summary.session_id)

    def discard_segment(self, segment_id: str) -> None:
        session_id = self.timeline.discard_segment(segment_id)
        if session_id:
            self._submit_ready_segment(session_id)

    def defer_summary_segment(self, segment_id: str) -> None:
        segment = self.timeline._sealed.get(segment_id)
        self.timeline.begin_persistence(segment_id)
        if segment is not None:
            self._submit_ready_segment(segment.session_id)

    def reconcile_summaries(
        self,
        summaries: tuple[RuntimeSummary, ...],
        *,
        remove_segment_ids: set[str] | frozenset[str] | tuple[str, ...] = (),
        completed_segment_id: str = "",
        source_summary: RuntimeSummary | None = None,
    ) -> None:
        previous_sessions = {summary.session_id for summary in self.timeline.summaries()
                             if summary.segment_id in remove_segment_ids}
        if source_summary is not None:
            self.timeline._record_summary_coverage(source_summary)
        self.timeline.reconcile_summaries(
            summaries,
            remove_segment_ids=remove_segment_ids,
            completed_segment_id=completed_segment_id,
        )
        # Monitor audits one physical source per model call. The reconciled
        # logical summaries belong in the timeline, with their canonical IDs.
        for summary in (source_summary,) if source_summary is not None else summaries:
            self.observability.summary_committed(summary)
        sessions = {summary.session_id for summary in summaries} | previous_sessions
        if source_summary is not None:
            sessions.add(source_summary.session_id)
        for session_id in sessions:
            self._memory_changed("summary_reconciled", session_id=session_id)
            if not self._closed:
                self.publish("memory.changed", RuntimeEvent(kind="summaries_reconciled", timestamp_ms=now_ms(),
                    session_id=session_id, ref=completed_segment_id, data={"summary_id": completed_segment_id}))
            self._submit_ready_segment(session_id)

    def _submit_ready_segment(self, session_id: str) -> None:
        segment = self.timeline.seal_ready(session_id)
        if segment is not None:
            self._submit_segment(segment)

    def request_history_summary(self, session_id: str, events: tuple[RuntimeEvent, ...], *, force: bool = False) -> bool:
        segment = self.timeline.request_history_summary(session_id, events, force=force)
        if segment is None:
            return False
        self._submit_segment(segment)
        return True

    def record_memory_event(self, payload: dict[str, Any]) -> bool | Awaitable[bool]:
        if self._closed:
            return False
        self.observability.emit("memory_changed", data=dict(payload))
        kind = str(payload.get("kind") or "memory_changed")
        request_id = str(payload.get("request_id") or "")
        key = (request_id, int(payload.get("revision") or 0))
        committed = bool(payload.get("persisted")) or any(
            item.get("persisted") for item in payload.get("operations") or () if isinstance(item, dict))
        changed = (kind == "facts_committed" or kind == "object_memory" and payload.get("stage") == "saved") or kind in {"object_corrected", "object_batch_committed", "object_summary_committed",
                           "person_identity_persisted", "segment_persisted"}
        if kind in {"object_corrected", "object_batch_committed", "object_summary_committed"}:
            self.content_changed("memory", ref=str(payload.get("ref") or ""),
                session_id=str(payload.get("session_id") or "default"), data={"kind": kind})
        elif kind == "memory_request_finished" and request_id and committed and key not in self._memory_content_commits:
            self._memory_content_commits.add(key)
            changed = True
            self.content_changed("memory", ref=request_id, session_id=str(payload.get("session_id") or "default"),
                                 persisted=True)
        if changed:
            self._memory_changed(kind, session_id=str(payload.get("session_id") or ""))
            self.publish("memory.changed", RuntimeEvent(
                kind=kind, timestamp_ms=now_ms(),
                session_id=str(payload.get("session_id") or "default"),
                ref=str(payload.get("request_id") or payload.get("segment_id") or payload.get("ref") or ""), data=dict(payload)))
        if kind in {"write_degraded", "identity_write_retrying", "segment_spool_failed", "object_segment_spool_failed"}:
            self.report_state(key="memory", status="degraded", reason=kind,
                              message="记忆写入暂不可用", severity="warning")
        elif kind in {"write_restored", "identity_write_restored"}:
            self.resolve_state(key="memory", reason=kind)
        if kind == "memory_request_finished" and self.owner_subscriptions is not None:
            return self.owner_subscriptions.memory_event(payload)
        # A notification is not acceptance by a reliable receipt consumer.
        return payload.get("kind") != "memory_request_finished"

    def append_event(self, event: RuntimeEvent) -> None:
        """Append a fact to the timeline without publishing it."""
        if self._closed:
            segment = self.timeline.append(event)
            if segment is not None:
                self._submit_segment(segment)
            return
        segment = self.timeline.append(event)
        if segment is not None:
            self._submit_segment(segment)

    def _submit_segment(self, segment: RuntimeSegment) -> None:
        # Persistence is an existing owner operation, never a public wake event.
        owners = getattr(self, "owner_subscriptions", None)
        if owners is not None:
            owners.submit_segment(segment)


    def _record_task(self, task: Any) -> None:
        if task.state == "running" and self._last_task_states.get(task.id) != "running":
            stopped = next((issue for issue in self.state.snapshot().issues
                            if issue.key == "runtime" and issue.active
                            and issue.status == "stopped" and issue.reason == "user_stop"), None)
            if stopped is not None:
                self.resolve_state(key="runtime", reason="task_started", message="新任务已开始执行")
        if task.state in {"completed", "failed", "cancelled"}:
            self.reviews.forget_task(task.session_id, task.id)
        self.reviews.sync_cadence()
        payload = task.model_dump(mode="python")
        payload["elapsed_ms"] = self.task_board.elapsed_ms(task.id)
        payload["previous_state"] = self._last_task_states.get(task.id, "")
        payload["previous_pause_reason"] = self._last_task_signatures.get(task.id, ("", None))[1]
        payload["revision"] = self.task_board.revision
        self._last_task_states[task.id] = task.state
        event = RuntimeEvent(
            kind="task_state",
            timestamp_ms=now_ms(),
            session_id=str(getattr(task, "session_id", "") or "default"),
            ref=task.id,
            data=payload,
        )
        self.append_event(event)
        signature = task.state, task.pause_reason
        if not self._closed and signature != self._last_task_signatures.get(task.id):
            self._last_task_signatures[task.id] = signature
            self.publish("task.state_changed", event)
        self.observability.emit(
            "task_changed",
            task_id=task.id,
            data={"task": payload, "revision": self.task_board.revision},
        )

    def _record_execution(self, task_id: str, snapshot: Any) -> None:
        """Publish the live execution sentence to the monitor, not the timeline."""

        self.observability.emit(
            "task_execution",
            task_id=task_id,
            data={
                "tool": str(getattr(snapshot, "tool", "") or ""),
                "phase": str(getattr(snapshot, "phase", "") or ""),
                "text": str(getattr(snapshot, "text", "") or ""),
                "body": str(getattr(snapshot, "body", "") or ""),
            },
        )
        task = self.task_board.get(task_id)
        if self._closed:
            return
        phase = (str(getattr(snapshot, "call_id", "")), str(getattr(snapshot, "phase", "")),
                 str(getattr(snapshot, "tool", "")), str(getattr(snapshot, "text", "")))
        if self._last_execution_phases.get(task_id) == phase:
            return
        self._last_execution_phases[task_id] = phase
        self.publish("task.execution_changed", RuntimeEvent(
            kind="task_execution", timestamp_ms=now_ms(),
            session_id=task.session_id if task is not None else "default", ref=task_id,
            data={"task_id": task_id, "call_id": str(getattr(snapshot, "call_id", "") or ""),
                  "phase": str(getattr(snapshot, "phase", "") or ""),
                  "tool": str(getattr(snapshot, "tool", "") or ""),
                  "text": str(getattr(snapshot, "text", "") or ""),
                  "body": str(getattr(snapshot, "body", "") or "")}))

    def report_state(
        self,
        *,
        key: str,
        status: str,
        reason: str = "",
        message: str = "",
        severity: str = "warning",
        active: bool = True,
        already_announced: bool = False,
    ) -> None:
        """Record one operational transition and wake Interaction exactly once."""

        current = next(
            (item for item in self.state.snapshot().issues if item.key == key),
            None,
        )
        issue = self.state.report_issue(
            key=key,
            status=status,
            reason=reason,
            message=message,
            severity=severity,
            active=active,
            already_announced=already_announced,
            changed_at_ms=now_ms(),
        )
        if issue is current:
            return
        self.observability.emit(
            "runtime_state_changed",
            session_id="default",
            data={
                "key": issue.key,
                "status": issue.status,
                "reason": issue.reason,
                "severity": issue.severity,
                "active": issue.active,
                "revision": issue.revision,
            },
        )
        topic = ("device.state_changed" if key in {"device_link", "visual", "motion", "camera", "microphone"}
                 or key.startswith("device.") else "runtime.issue")
        self.publish(topic, RuntimeEvent(topic, issue.changed_at_ms,
            session_id=self.dispatch.session_id, ref=issue.key, data={"issue": issue}))

    def resolve_state(
        self,
        *,
        key: str,
        status: str = "recovered",
        reason: str = "",
        message: str = "",
    ) -> bool:
        """Resolve an active issue without inventing a startup recovery."""

        current = next(
            (item for item in self.state.snapshot().issues if item.key == key),
            None,
        )
        if current is None or not current.active:
            return False
        self.report_state(
            key=key,
            status=status,
            reason=reason,
            message=message,
            severity="info",
            active=False,
        )
        return True

    def _record_plan(self, plan: Plan) -> None:
        payload = plan.model_dump(mode="python")
        task = self.task_board.get(plan.task_id)
        self.append_event(RuntimeEvent(
            kind="plan_changed",
            timestamp_ms=now_ms(),
            session_id=(
                str(task.session_id or "default")
                if task is not None
                else "runtime"
            ),
            ref=plan.id,
            data=payload,
        ))
        self.observability.emit(
            "plan_changed",
            task_id=plan.task_id,
            data={"plan": payload, "revision": self.plans.revision},
        )


    def _record_mission(self, state: Any) -> None:
        self.reviews.sync_cadence()
        payload = state.model_dump(mode="python")
        self.append_event(RuntimeEvent(
            kind="mission_state",
            timestamp_ms=now_ms(),
            session_id="runtime",
            data=payload,
        ))
        self.observability.emit("mission_changed", data={"mission_state": payload})

    def _record_reminder(self, state: Any) -> None:
        payload = state.model_dump(mode="python")
        self.append_event(RuntimeEvent(
            kind="reminder_state", timestamp_ms=now_ms(),
            session_id="runtime", data=payload,
        ))
        board = self.reminders.board(self.dispatch.session_id)
        self.observability.emit("reminder_changed", data={"reminder_state": board.model_dump(mode="python")})


def person_identity_events(observation: BrainInput) -> tuple[RuntimeEvent, ...]:
    if observation.trigger != "frame" or not is_decision_frame(observation):
        return ()
    labels = {
        "face_identity_candidate": "人物身份已知、待确认",
        "face_identity_confirmed": "人物身份确认",
    }
    events: list[RuntimeEvent] = []
    for index, person in enumerate(observation.metadata.get("person_events") or ()):
        if not isinstance(person, dict) or person.get("type") not in labels:
            continue
        kind = person["type"]
        event_id = str(person.get("id") or f"{observation.input_id}:person:{index}")
        timestamp = person.get("timestamp_ms")
        name = str(person.get("display_name") or person.get("person_id") or "姓名未提供").strip()
        events.append(RuntimeEvent(
            kind=kind,
            timestamp_ms=int(observation.timestamp_ms if timestamp is None else timestamp),
            session_id=observation.session_id,
            ref=event_id,
            id=event_id,
            data={"person_event": dict(person), "metadata": dict(observation.metadata),
                  "history_text": f"{labels[kind]}：{name}"},
        ))
    return tuple(events)


def event_from_input(observation: BrainInput) -> RuntimeEvent | None:
    if observation.trigger == "frame":
        if not is_decision_frame(observation) or observation.image is None:
            return None
        return RuntimeEvent(
            kind="frame",
            timestamp_ms=observation.timestamp_ms,
            session_id=observation.session_id,
            ref=observation.image.id if observation.image is not None else "",
            data={
                "metadata": dict(observation.metadata),
                "frame": visual_frame(observation),
                **({"history_text": f"视觉事件：{observation.metadata['visual_event_text']}"}
                   if observation.metadata.get("visual_event_text") else {}),
            },
        )
    text = str(observation.text.value or "").strip() if observation.text is not None else ""
    return RuntimeEvent(
        kind=observation.trigger,
        timestamp_ms=observation.timestamp_ms,
        session_id=observation.session_id,
        ref=observation.text.id if observation.text is not None else observation.input_id,
        data={"text": text, "metadata": dict(observation.metadata)},
    )


def now_ms() -> int:
    import time

    return int(time.time() * 1000)


def _retrieve_background_exception(task: Any) -> None:
    """Mission mirroring runs detached behind task events; its failures are
    logged by the store itself, never raised into the event loop."""

    if getattr(task, "cancelled", lambda: False)():
        return
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass


def is_decision_frame(observation: BrainInput) -> bool:
    return observation.metadata.get("decision_eligible") is not False


def visual_frame(observation: BrainInput) -> VisualFrameInput | None:
    if observation.image is None or not isinstance(observation.image.value, dict):
        return None
    try:
        return VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return None


def snapshot_of(value: Any) -> dict[str, Any]:
    snapshot = getattr(value, "snapshot", None)
    if not callable(snapshot):
        return {}
    try:
        result = to_jsonable(snapshot())
        return dict(result) if isinstance(result, dict) else {}
    except Exception:
        return {}
