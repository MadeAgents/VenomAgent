# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping

from main_agent.contracts import BrainInput
from main_agent.perception.visual_images import prepare_frame_images
from main_agent.runtime import ObservationHub, Task, TaskBoard, TaskInbox
from main_agent.runtime.execution.control import BrainOutput, RuntimeControl, parse_llm_response
from main_agent.runtime.observability import RuntimeObservability
from main_agent.runtime.content.work.task_inputs import TaskSupplement
from main_agent.tools import InvocationContext, ToolCall, ToolResult

from .context import TaskContextBuilder, _frame, _image_url
from .decision import TASK_DECISION_MAX_TOKENS, TaskDecisionEngine


def _hit_output_limit(response: object) -> bool:
    """Return true for a length-capped TaskBrain completion.

    Some compatible gateways omit ``finish_reason`` even when usage reaches
    the requested ceiling, so the token count is the portable fallback.
    """
    usage = getattr(response, "usage", None)
    completion_tokens = 0
    if isinstance(usage, Mapping):
        try:
            completion_tokens = int(usage.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            completion_tokens = 0
    raw = getattr(response, "raw", None)
    finish_reason = ""
    if isinstance(raw, Mapping):
        finish_reason = str(raw.get("finish_reason") or "").strip().lower()
        provider_response = raw.get("response")
        choices = getattr(provider_response, "choices", None) or ()
        if not finish_reason and choices:
            finish_reason = str(
                getattr(choices[0], "finish_reason", None)
                or getattr(choices[0], "stop_reason", None)
                or ""
            ).strip().lower()
    return (
        finish_reason in {"length", "max_tokens", "max_output_tokens", "max_token_completion"}
        or completion_tokens >= TASK_DECISION_MAX_TOKENS
    )

_FRESH_FACE_MAX_AGE_MS = 150
_TASK_STATE_TOOLS = frozenset({
    "task_pause",
    "task_complete",
    "task_fail",
    "task_report",
    "catalog_list", "subscription_update", "event_register", "event_publish", "skill_search", "skill_load",
})


def _tracks_execution(call: ToolCall) -> bool:
    """Device and navigation calls own the snapshot. Task-state tools do not."""

    return call.name not in _TASK_STATE_TOOLS


def _action_label(call: ToolCall) -> str:
    if call.name == "robot_execute":
        return str(call.arguments.get("code") or "").strip() or call.name
    return call.name


def _settled_face_frame(frame: object | None) -> bool:
    """Tracked or aging boxes are the previous pose, not the stopped camera."""

    status = str(getattr(frame, "face_status", "") or "")
    try:
        age_ms = int(getattr(frame, "annotation_age_ms", 0) or 0)
    except (TypeError, ValueError):
        return False
    if status == "tracked" or age_ms >= _FRESH_FACE_MAX_AGE_MS:
        return False
    return status in {"fresh", "empty"}


class TaskBrainRunner:
    """Execute exactly one Runtime-started task; it has no idle loop."""

    def __init__(
        self,
        task_board: TaskBoard,
        context: TaskContextBuilder,
        decision_engine: TaskDecisionEngine,
        control: RuntimeControl,
        observability: RuntimeObservability | None = None,
        *,
        subscribe,
        read,
        visual_revision=None,
        wait_visual=None,
        observations: ObservationHub | None = None,
        task_inputs: TaskInbox | None = None,
        result_frame_timeout_sec: float = 3.0,
    ) -> None:
        self.task_board = task_board
        self.observations = observations
        self._read, self._subscribe = read, subscribe
        self._visual_revision, self._wait_visual = visual_revision, wait_visual
        self.context = context
        self.decision_engine = decision_engine
        self.control = control
        self.observability = observability or RuntimeObservability()
        self.task_inputs = task_inputs or TaskInbox(task_board)
        self._active: asyncio.Task[None] | None = None
        self._active_task_id = ""
        self._execution: asyncio.Task[None] | None = None
        self._interrupted = False
        self._task_subscription = subscribe("task.state_changed", callback=lambda event: self._task_changed(task_board.get(event.ref)))
        self._unsubscribe = self._task_subscription.close
        self._result_frame_timeout_sec = max(0.0, result_frame_timeout_sec)

    async def run_task(self, initial: Task) -> None:
        self._active = asyncio.current_task()
        self._active_task_id = initial.id
        reason = "task_started"
        try:
            while True:
                current = self.task_board.get(initial.id)
                if current is None or current.state != "running":
                    return
                self._interrupted = False
                self._execution = asyncio.create_task(
                    self._run_task(current, reason=reason), name=f"task-execution:{initial.id}",
                )
                try:
                    await self._execution
                except asyncio.CancelledError:
                    if not self._interrupted or asyncio.current_task().cancelling():
                        raise
                    reason = "interaction_supplement"
                else:
                    return
        finally:
            self._execution = None
            if self._active is asyncio.current_task():
                self._active = None
                self._active_task_id = ""

    async def _run_task(self, initial: Task, *, reason: str) -> None:
        """Run on task start, tool results, and Interaction supplements only.

        Perception keeps updating the shared visual window independently.
        Each turn reads its latest images through the context builder; frames
        and elapsed time never trigger a task turn on their own.
        """

        if initial.state != "running":
            return
        task_input_subscription = self.task_inputs.subscribe(initial.id, session_id=initial.session_id)
        trigger = asyncio.Event()
        trigger.set()
        pending_reason = reason
        pending_session_id = str(initial.session_id or "default")
        pending_source_timestamp_ms = int(initial.source_timestamp_ms or 0)
        if reason == "interaction_supplement":
            pending = self.task_inputs.snapshot(initial.id)
            if pending:
                pending_source_timestamp_ms = pending[-1].timestamp_ms
                if pending_session_id == "default":
                    pending_session_id = str(pending[-1].session_id or "default")

        async def consume_supplements() -> None:
            nonlocal pending_reason, pending_session_id
            nonlocal pending_source_timestamp_ms
            while True:
                supplement = await task_input_subscription.get()
                task_session = str(initial.session_id or "default")
                if task_session != "default" and str(
                    supplement.session_id or "default"
                ) != task_session:
                    continue
                pending_reason = "interaction_supplement"
                pending_session_id = (
                    task_session
                    if task_session != "default"
                    else str(supplement.session_id or "default")
                )
                pending_source_timestamp_ms = supplement.timestamp_ms
                trigger.set()
                if supplement.interrupt and self._execution is not None:
                    self._interrupted = True
                    self.control.cancel(InvocationContext(scope="task", task_id=initial.id, session_id=initial.session_id))
                    self._execution.cancel()

        consumers = (
            asyncio.create_task(
                consume_supplements(),
                name=f"task-supplements:{initial.id}",
            ),
        )
        try:
            while True:
                task = self.task_board.get(initial.id)
                if task is None or task.state != "running":
                    return
                await trigger.wait()
                trigger.clear()
                current = self.task_board.get(initial.id)
                if current is None or current.state != "running":
                    return
                reason = pending_reason
                session_id = pending_session_id
                source_timestamp_ms = pending_source_timestamp_ms
                # Every wake source rewrites the pending fields before setting
                # the trigger; the reset only keeps a stale wake from leaking
                # into the next turn if one ever forgets.
                pending_reason = ""
                pending_session_id = str(initial.session_id or "default")
                pending_source_timestamp_ms = 0
                turn = self.observability.begin_turn(
                    scope="task",
                    task_id=initial.id,
                    session_id=session_id,
                    source="task",
                    trigger=reason,
                    reason=reason,
                    source_timestamp_ms=source_timestamp_ms,
                    input_data={
                        "task_id": initial.id,
                        "task": initial.content,
                    },
                )
                outcomes = []
                try:
                    context_started = time.perf_counter()
                    context = await self.context.build(
                        initial.id,
                        reason=reason,
                        session_id=session_id,
                        source_timestamp_ms=source_timestamp_ms,
                    )
                    self._require_running(initial.id)
                    self.observability.context_built(
                        turn,
                        messages=context.messages,
                        manifest=context.manifest,
                        duration_ms=(time.perf_counter() - context_started) * 1000,
                    )
                    protocol_retried = False
                    while True:
                        llm_started = time.perf_counter()
                        try:
                            response = await self.decision_engine.decide(context)
                        except Exception as exc:
                            self.observability.llm_finished(
                                turn,
                                messages=context.messages,
                                response=None,
                                duration_ms=(time.perf_counter() - llm_started) * 1000,
                                error=exc,
                            )
                            raise
                        self.observability.llm_finished(
                            turn,
                            messages=context.messages,
                            response=response,
                            duration_ms=(time.perf_counter() - llm_started) * 1000,
                        )
                        self._require_running(initial.id)
                        # Task Brain communicates exclusively through tools.
                        # Keep visible/provider reasoning in observability, but
                        # never expose it as a Task result.
                        parsed = parse_llm_response(response)
                        if parsed.tool_calls:
                            break
                        if protocol_retried:
                            raise ValueError(
                                "Task Brain 未调用工具：每轮必须执行工具、task_pause 或结束任务。"
                            )
                        hit_output_limit = _hit_output_limit(response)
                        # A role=tool message without a matching assistant tool
                        # call is invalid OpenAI chat history.  Context records
                        # an explicitly labelled Runtime tool_result as a user
                        # message, then gives the model one bounded repair try.
                        self.context.append_protocol_feedback(
                            initial.id,
                            max_tokens=TASK_DECISION_MAX_TOKENS,
                            output_limited=hit_output_limit,
                        )
                        protocol_retried = True
                        context_started = time.perf_counter()
                        context = await self.context.build(
                            initial.id,
                            reason=(
                                "protocol_retry:max_tokens"
                                if hit_output_limit else "protocol_retry:missing_tool"
                            ),
                            session_id=context.session_id,
                            source_timestamp_ms=source_timestamp_ms,
                        )
                        self._require_running(initial.id)
                        self.observability.context_built(
                            turn,
                            messages=context.messages,
                            manifest=context.manifest,
                            duration_ms=(time.perf_counter() - context_started) * 1000,
                        )
                    if len(parsed.tool_calls) > 1:
                        raise ValueError("Task Brain 每轮只能调用一个工具；本轮工具均未执行。")
                    for call in parsed.tool_calls:
                        self._require_running(initial.id)
                        spec = self.control._tools.registry.resolve("task", call.name)
                        tracked = _tracks_execution(call) and spec is not None and spec.implemented
                        if tracked:
                            self.task_board.note_dispatch(
                                initial.id,
                                call.name,
                                f"已下发 {_action_label(call)}",
                                call_id=call.id,
                            )
                        try:
                            outcome = await self.control.handle_output(
                                BrainOutput(text="", tool_calls=(call,)),
                                InvocationContext(
                                    scope="task", task_id=initial.id,
                                    session_id=context.session_id, turn_id=turn.id,
                                ),
                            )
                        except asyncio.CancelledError:
                            if tracked:
                                self.task_board.note_result(
                                    initial.id,
                                    ok=False,
                                    text=f"{_action_label(call)} 被中断",
                                    call_id=call.id,
                                )
                            # Resume must know an attempted action was interrupted,
                            # even if Control never received a final device result.
                            self.context.append_tool_result(initial.id, call, ToolResult(
                                call.id, "cancelled", "执行被中断，实际动作效果需重新确认。",
                            ))
                            raise
                        completed_at_ms = time.time_ns() // 1_000_000
                        if tracked:
                            ok = all(result.status == "completed" for result in outcome.results)
                            self.task_board.note_result(
                                initial.id,
                                ok=ok,
                                text=f"{_action_label(call)} {'完成' if ok else '失败'}",
                                call_id=call.id,
                            )
                        outcomes.append(outcome)
                        for result in outcome.results:
                            self.context.append_tool_result(initial.id, call, result)
                        if call.name == "task_pause" and any(
                            result.status == "completed" for result in outcome.results
                        ):
                            await self.task_board.transition(
                                initial.id, "paused", pause_reason="blocked",
                                message=str(call.arguments.get("message") or "").strip(),
                            )
                            break
                        current = self.task_board.get(initial.id)
                        if current is None or current.state != "running":
                            break
                        if tracked and call.name not in {"skill_search", "skill_load"}:
                            observation = await self._result_frame(
                                initial.id,
                                context.session_id,
                                completed_at_ms,
                                require_settled_face=False,
                            )
                            if observation is not None:
                                await prepare_frame_images((_frame(observation),), resolution="original")
                            self.context.append_observation(
                                initial.id, observation,
                                label=f"工具 {call.name}（{call.id}）执行后画面",
                            )
                    if outcomes and not trigger.is_set():
                        # Preserve a supplement received during execution/capture.
                        pending_reason = "tool_result"
                        pending_session_id = context.session_id
                        pending_source_timestamp_ms = 0
                        trigger.set()
                except asyncio.CancelledError:
                    self.observability.finish_turn(
                        turn,
                        outcomes=tuple(outcomes),
                        status="cancelled",
                    )
                    raise
                except Exception as exc:
                    self.observability.finish_turn(
                        turn,
                        outcomes=tuple(outcomes),
                        status="failed",
                        error=exc,
                    )
                    raise
                else:
                    self.observability.finish_turn(turn, outcomes=tuple(outcomes))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            current = self.task_board.get(initial.id)
            if current is not None and current.state == "running":
                await self.task_board.transition(
                    initial.id,
                    "failed",
                    message=str(exc) or type(exc).__name__,
                )
        finally:
            current = self.task_board.get(initial.id)
            if current is None or current.state in {"completed", "failed", "cancelled"}:
                self.context.drop(initial.id)
            task_input_subscription.close()
            for consumer in consumers:
                consumer.cancel()
            await asyncio.gather(*consumers, return_exceptions=True)

    def _require_running(self, task_id: str) -> None:
        current = self.task_board.get(task_id)
        if current is None or current.state != "running" or self._interrupted:
            raise asyncio.CancelledError

    def _task_changed(self, task: Task) -> None:
        if task is None:
            return
        # A paused task can be cancelled without starting a runner again.
        # Active tasks clean up in finally, after recording their last result.
        if task.id != self._active_task_id and task.state in {"completed", "failed", "cancelled"}:
            self.context.drop(task.id)

    async def _result_frame(
        self,
        task_id: str,
        session_id: str,
        after_ms: int,
        *,
        require_settled_face: bool = False,
    ) -> BrainInput | None:
        """Wait only at a tool boundary; camera frames never schedule turns."""
        def qualifies(observation: BrainInput) -> bool:
            if observation.session_id != session_id or not _image_url(observation):
                return False
            frame = _frame(observation)
            captured_ms = int(frame.source_ts or observation.timestamp_ms) if frame else 0
            if captured_ms <= after_ms:
                return False
            if require_settled_face and not _settled_face_frame(frame):
                return False
            return True

        try:
            async with asyncio.timeout(self._result_frame_timeout_sec):
                while True:
                    revision = self._visual_revision() if self._visual_revision is not None else 0
                    frames = await self._read("frames", {
                        "session_id": session_id, "anchor_timestamp_ms": 0, "count": 0})
                    for observation in reversed(frames):
                        if qualifies(observation):
                            return observation
                    if self._wait_visual is not None:
                        await self._wait_visual(revision)
                    else:
                        await asyncio.sleep(0.05)
        except TimeoutError:
            return None

    async def close(self) -> None:
        self._unsubscribe()
        if self._active is not None and self._active is not asyncio.current_task():
            self._active.cancel()
            await asyncio.gather(self._active, return_exceptions=True)
        self._active = None
        await self.context.close()

    def snapshot(self) -> dict[str, object]:
        return {
            "active": self._active is not None and not self._active.done(),
            "visible_tools": list(self.visible_tool_names()),
        }

    def visible_tool_names(self) -> tuple[str, ...]:
        return self.decision_engine.visible_tool_names()
