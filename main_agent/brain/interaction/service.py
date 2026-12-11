# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

from main_agent.contracts import BrainInput
from main_agent.contracts.output import split_speech_text
from main_agent.perception.person_events import PERSON_EVENT_TYPES
from providers.llm import LLMMessage
from providers.llm.streaming import StreamParseError
from main_agent.runtime import DeferredBoard, ObservationHub, PlanBoard, Task, TaskBoard
from main_agent.runtime.content.work.contracts import TERMINAL_TASK_STATES
from main_agent.runtime.execution.control import BrainOutput, RuntimeControl, parse_llm_response
from main_agent.runtime.observability import RuntimeObservability
from main_agent.runtime.scheduling.review import (
    RuntimeReviewScheduler, primary_cause,
    review_causes, review_data,
)
from main_agent.runtime.scheduling.dispatch import (
    InteractionDispatch, _frame_trigger_metadata, _visual_wake_reason,
    _is_event_visual_reason, _is_ordinary_visual_reason, _is_protected_review,
    _pending_priority, _memory_result_key, _pending_coalesce_key, _person_events,
)
from main_agent.tools import InvocationContext, ToolCall, ToolResult
from main_agent.tools.builtins.interaction import STOP_ACK_TEXT
from main_agent.runtime.content.work.reminder import ReminderOccurrence, ReminderStore

from .context import InteractionContextBuilder, _clock, _reason_label, interaction_query
from .decision import InteractionDecisionEngine
from .streaming import StreamingReply
from .gate import EchoGuard, EchoMatch, calls_robot_name, is_stop

_USER_TRIGGERS = frozenset({"speech_final", "text", "manual"})
_INTERNAL_EXECUTION_TOOLS = frozenset({"catalog_list", "memory_search", "take_note"})
# Echo filtering stays disabled independently of busy semantic gate drops.
_ECHO_DROP_ENABLED = False

logger = logging.getLogger(__name__)
_REPLY_TURN_FAIL_NOTICE = "我暂时转不过去，先直接回答你。"


class InteractionBrainService:
    """Always-on interaction brain: dialogue and mission follow-up."""

    def __init__(
        self,
        observations: ObservationHub,
        task_board: TaskBoard,
        context: InteractionContextBuilder,
        decision: InteractionDecisionEngine,
        control: RuntimeControl,
        observability: RuntimeObservability | None = None,
        *,
        dispatch: InteractionDispatch,
        subscribe: Callable[..., Any],
        reminder_store: ReminderStore | None = None,
        on_interrupt: Callable[[str], Awaitable[None] | None] = None,
        speech_output: Any | None = None,
        agent_speaking: Callable[[], bool] | None = None,
        agent_muted: Callable[[], bool] | None = None,
        agent_playback: Callable[[], dict[str, Any]] | None = None,
        proactive_enabled: bool = True,
        plan_board: PlanBoard | None = None,
        on_state_change: Callable[..., Awaitable[None] | None] | None = None,
        deferred: DeferredBoard | None = None,
        gate: Any | None = None,
        echo: EchoGuard | None = None,
        views: Any | None = None,
        default_session_id: str = "default",
        speaker_turn_policy: Any | None = None,
    ) -> None:
        self.observations = observations
        self.task_board = task_board
        self.context = context
        self.decision = decision
        self.control = control
        self.observability = observability or RuntimeObservability()
        self.dispatch = dispatch
        self.dispatch.emit_drop = self._emit_queue_drop
        self.dispatch.defer = self._defer_input
        self._review_scheduler: RuntimeReviewScheduler | None = None
        self._reminders = reminder_store
        self._reminder_sources: dict[str, BrainInput] = {}
        self._reminder_active_id = ""
        self._reminder_active_ids: set[str] = set()
        self._reminder_audio_interrupted = False
        self._reminder_last_attempt: dict[str, float] = {}
        self._on_interrupt = on_interrupt
        self._speech_output = speech_output
        self.output_deliveries = None
        # Live playback probe owned by the runtime audio boundary: busy is not
        # only brain inference — a broadcast still in flight must also hold
        # the floor even after its decision turn has ended.
        self._agent_speaking = agent_speaking
        self._agent_muted = agent_muted
        # What is being broadcast (text) and by which brain (origin), for the
        # gate's busy evidence: submit cuts it, so the gate must see it.
        self._agent_playback = agent_playback
        self.dispatch.output_origin = self._playing_origin
        self.dispatch.proactive_enabled = bool(proactive_enabled)
        self._on_state_change = on_state_change
        self._subscription = observations.subscribe()
        # User turns preempt env turns: the fast lane is drained first, and the
        # running turn's scheduling rank is exposed for ingress preemption.
        self._person_event_inflight: set[str] = set()
        self._person_event_done: dict[str, None] = {}
        self._person_recheck_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._person_rechecked: dict[tuple[str, str], None] = {}
        self._closing = False
        self._workers: list[asyncio.Task[None]] = []
        self._asr_announced_outages: deque[str] = deque(maxlen=32)
        self._asr_notice_tasks: set[asyncio.Task[None]] = set()
        self._ordinary_visual_cutoff_at = float("-inf")
        self._ordinary_visual_preempted = False
        self._turn_spoken_text = ""
        self._turn_reminder_delivered: set[str] = set()
        self._turn_reminder_action_succeeded = False
        self._turn_reminder_speech_attempted = False
        self._turn_condition_resolutions: list[dict] = []
        self._condition_deliveries: set[asyncio.Task] = set()
        # Gate evidence, kept as one-line summaries: who is on camera right
        # now, and the last completed user->robot exchange.
        self._last_scene = ""
        self._last_scene_at = 0.0
        self._last_exchange = ""
        # Runtime-owned parking lot for displaced or gated inputs. One
        # recall_review turn judges and clears the whole board.
        self._deferred = deferred if deferred is not None else DeferredBoard()
        self._gate = gate
        # Echo protection fronting every route: the robot must not hear its
        # own broadcast back as a user turn.
        self._echo = echo if echo is not None else EchoGuard()
        # Runtime owns the shared snapshot and the lifetime of prefetched reads.
        self._views = views
        self._memory_prefetch: tuple[str, asyncio.Task[Any]] | None = None
        self._memory_result_ack: Callable[[str, int], Any] | None = None
        self._default_session_id = dispatch.session_id
        self._speaker_turn_policy = speaker_turn_policy
        self._reply_turn_answers: dict[str, str] = {}
        self._reply_turn_epoch = 0
        self._reply_turn_speaking = False
        self._reply_turn_deliveries: set[asyncio.Task] = set()
        self._review_fired = False
        self._last_task_states = {task.id: (task.state, task.message, task.pause_reason) for task in task_board.snapshot()}
        self._last_execution_text: dict[str, str] = {}
        self._content_subscriptions = (
            subscribe("task.state_changed", callback=self._task_event),
            subscribe("task.execution_changed", callback=self._execution_event),
        )


    def discard_speaker_turn_review(self, *, interrupt_speech: bool = True) -> None:
        """A new utterance supersedes a pending answer from a posture turn."""
        speaking = self._reply_turn_speaking
        self._reply_turn_answers.clear()
        self._reply_turn_epoch += 1
        if interrupt_speech and speaking and self._on_interrupt is not None:
            result = self._on_interrupt("new_user_speech")
            if hasattr(result, "__await__"):
                asyncio.get_running_loop().create_task(result)
        kept: deque[tuple[BrainInput | None, str]] = deque()
        for source, reason in self.dispatch.environment:
            if review_data(source):
                causes = review_causes(source)
                filtered = [cause for cause in causes if not self._is_speaker_turn_review(cause)]
                if len(filtered) != len(causes):
                    if not filtered:
                        continue
                    data = review_data(source)
                    source = replace(source, metadata={
                        **source.metadata,
                        "runtime_review": {**data, "causes": filtered},
                    })
                    kept.append((source, reason))
                    continue
            if self._is_speaker_turn_review(reason):
                continue
            kept.append((source, reason))
        self.dispatch.environment = kept
        if interrupt_speech and (self._is_speaker_turn_review(self.dispatch.reason) or any(
            self._is_speaker_turn_review(cause)
            for cause in review_causes(self.dispatch.source, self.dispatch.reason or "")
        )):
            self.dispatch.interrupt("new_user_speech")

    def _is_speaker_turn_review(self, reason: str) -> bool:
        if not reason.startswith(("task_review:", "task_execution:")):
            return False
        task_id = reason.split(":", 2)[1] if ":" in reason else ""
        task = self.task_board.get(task_id)
        return task is not None and task.purpose == "reply_turn"

    def set_proactive_enabled(self, enabled: bool) -> None:
        self.dispatch.proactive_enabled = bool(enabled)
        self._review_finished()

    def set_review_scheduler(self, scheduler: RuntimeReviewScheduler) -> None:
        self._review_scheduler = scheduler

    def _review_finished(self) -> None:
        if self._review_scheduler is not None:
            self._review_scheduler.reset()

    def note_external_activity(self, source: BrainInput) -> None:
        """Restart quiet time on genuine inputs, independently of decision admission."""
        if self._review_scheduler is None or review_data(source) or source.metadata.get("system_origin"):
            return
        if _is_background(source):
            return
        if source.trigger == "frame":
            # Only a semantic visual event postpones inspection. Ambient pixel
            # changes remain below review and may be cancelled by a due tick.
            if not _is_event_visual_reason(_visual_wake_reason(source)):
                return
        elif source.trigger not in _USER_TRIGGERS and not source.trigger.startswith("speech_"):
            return
        self._review_scheduler.reset()
        # The arriving event owns the new countdown and must not be absorbed
        # by a heartbeat that it just made obsolete.
        self.dispatch.discard_environment(lambda source, reason: review_data(source).get("mode") == "heartbeat")

    def _request_review(self, cause: str, source: BrainInput | None = None) -> None:
        if self._closing:
            return
        if self._review_scheduler is not None:
            self._review_scheduler.request(cause, source)
        else:
            # Standalone interaction services have no runtime heartbeat owner.
            self._offer(source, cause)

    def offer_runtime_review(self, source: BrainInput) -> None:
        """Admit Runtime's unified review, retaining durable reminder routing."""
        cause = primary_cause(source, "review")
        if cause.startswith("reminder_review:"):
            occurrence_id = cause.partition(":")[2]
            occurrence = next((row for row in self._reminders.pending()
                               if row.id == occurrence_id), None) if self._reminders else None
            if occurrence is not None:
                self._enqueue_reminder(occurrence, source)
            return
        if review_data(source).get("mode") != "heartbeat":
            # An immediate event replaces any old inspection, regardless of its
            # queue position. The completion callback starts the new countdown.
            self.dispatch.discard_environment(lambda source, reason: review_data(source).get("mode") == "heartbeat")
        self._offer(source, "review")


    def offer_reminder_review(self, occurrence: ReminderOccurrence) -> None:
        """A durable timed wake has its own protected lane and never coalesces."""
        if self._reminders is None or not any(
            row.id == occurrence.id for row in self._reminders.pending()
        ):
            return
        if occurrence.id in self._reminder_active_ids or any(
            item.id == occurrence.id for item in self.dispatch.reminders
        ) or any(occurrence.id in source.metadata.get("reminder_occurrence_ids", ())
                 for source in self._reminder_sources.values()):
            return
        if time.monotonic() - self._reminder_last_attempt.get(occurrence.id, -1e9) < 30:
            return
        if occurrence.source_event_id:
            siblings = tuple(row for row in self._reminders.pending()
                             if row.source_event_id == occurrence.source_event_id
                             and row.source_session_id == occurrence.source_session_id)
            self.offer_event_reminders(siblings)
            return
        if self._review_scheduler is not None:
            self._request_review(f"reminder_review:{occurrence.id}")
            return
        self._enqueue_reminder(occurrence)

    def offer_event_reminders(self, occurrences, source=None) -> None:
        """One protected turn for one source event, including all matched reminders."""
        if not occurrences:
            return
        first = occurrences[0]
        if self._reminders is not None:
            groups = {}
            for row in occurrences:
                reminder = self._reminders.get(row.reminder_id)
                if reminder is not None:
                    groups.setdefault(reminder.session_id, []).append(row)
            if len(groups) > 1:
                for group in groups.values():
                    self.offer_event_reminders(tuple(group))
                return
        if source is None:
            reminder = self._reminders.get(first.reminder_id) if self._reminders else None
            source = BrainInput(input_id="reminder-event:" + first.source_event_id,
                session_id=reminder.session_id if reminder else first.source_session_id,
                embodiment_id="runtime", timestamp_ms=first.source_timestamp_ms, trigger="manual",
                text=None, image=None, audio=None, metadata={"system_origin": True})
        source = replace(source, metadata={**source.metadata,
            "reminder_occurrence_ids": [row.id for row in occurrences],
            "subscribed_event": {"name": first.source_event_name, "id": first.source_event_id,
                "ref": first.source_ref, "timestamp_ms": first.source_timestamp_ms,
                "data": first.source_data}})
        self._enqueue_reminder(first, source)

    def _enqueue_reminder(self, occurrence: ReminderOccurrence, source: BrainInput | None = None) -> None:
        self._cancel_ordinary_visual()
        if source is not None:
            self._reminder_sources[occurrence.id] = source
        self.dispatch.enqueue_reminder(occurrence)
        if self.dispatch.active is not None and not self.dispatch.active.done():
            if self.dispatch.scheduling_type != "priority_speech":
                if self.dispatch.source is not None:
                    self._defer_input(self.dispatch.source, "reminder_due")
                self.dispatch.interrupt("reminder_due")

    def note_output_interrupted(self) -> None:
        if self.dispatch.reminder_output_protected:
            self._reminder_audio_interrupted = True

    def _cancel_ordinary_visual(self) -> None:
        """Reviews absorb queued pixel events and preempt their decision slot."""
        self._ordinary_visual_cutoff_at = time.monotonic()
        discarded = self.dispatch.discard_environment(lambda source, reason: _is_ordinary_visual_reason(reason))
        discarded += int(self._subscription.discard_frame_if(
            lambda frame: _is_ordinary_visual_reason(_visual_wake_reason(frame))
        ))
        if discarded:
            self.observability.emit("interaction_queue_discarded", scope="interaction",
                session_id=self._default_session_id,
                data={"count": discarded, "reason": "review_preempts_visual_frame"})
        reason = self.dispatch.dispatched_reason or self.dispatch.reason
        if _is_ordinary_visual_reason(reason) and not self._ordinary_visual_preempted:
            if self.dispatch.interrupt("review_preempts_visual_frame"):
                self._ordinary_visual_preempted = True

    def _ordinary_visual_is_stale(self, source: BrainInput | None, reason: str) -> bool:
        if not _is_ordinary_visual_reason(reason) or source is None:
            return False
        emitted_at = source.metadata.get("visual_trigger_emitted_at")
        return isinstance(emitted_at, (int, float)) and emitted_at <= self._ordinary_visual_cutoff_at

    def _ordinary_visual_busy(self) -> bool:
        """Admit ambient frames when Interaction is free, even during a running Task."""

        return bool(
            self.dispatch.active is not None
            or self._speaking_now()
            or self.dispatch.input_routing
            or self._report_floor_held()
            or self.dispatch.report_settling
            or self._reminder_active_id
            or self.dispatch.reminder_output_protected
            or self.dispatch.users
            or self.dispatch.reminders
            or self.dispatch.environment
        )

    def _ordinary_visual_output_active(self) -> bool:
        return (_is_ordinary_visual_reason(self.dispatch.last_spoken_reason)
                and self._playing_origin() in {"", "interaction"})

    def offer_state_review(
        self,
        key: str,
        transition: str,
        *,
        front: bool = False,
    ) -> None:
        """Queue one operational-state review; newest transition per key wins."""

        normalized_key = str(key or "runtime").strip() or "runtime"
        normalized_transition = str(transition or "changed").strip() or "changed"
        # ASR health already has a deterministic notice and recovery is silent.
        if normalized_key == "asr" and normalized_transition in {"retrying", "recovered"}:
            return
        self._request_review(f"state_review:{normalized_key}:{normalized_transition}")

    async def run(self) -> None:
        self._workers = [
            asyncio.create_task(self._observation_loop(), name="interaction-observations"),
        ]
        try:
            await asyncio.gather(*self._workers)
        finally:
            for worker in self._workers:
                worker.cancel()
            await asyncio.gather(*self._workers, return_exceptions=True)
            self._workers.clear()

    async def close(self) -> None:
        self._closing = True
        deliveries = (*self._reply_turn_deliveries, *self._condition_deliveries)
        for delivery in deliveries:
            delivery.cancel()
        await asyncio.gather(*deliveries, return_exceptions=True)
        self._reply_turn_deliveries.clear()
        self._condition_deliveries.clear()
        rechecks = tuple(self._person_recheck_tasks.values())
        for task in rechecks:
            task.cancel()
        await asyncio.gather(*rechecks, return_exceptions=True)
        self._person_recheck_tasks.clear()
        self._cancel_memory_prefetch()
        for subscription in self._content_subscriptions:
            subscription.close()
        self.observations.unsubscribe(self._subscription)
        for worker in self._workers:
            worker.cancel()
        for task in self._asr_notice_tasks:
            task.cancel()
        await asyncio.gather(*self._asr_notice_tasks, return_exceptions=True)
        close_context = getattr(self.context, "close", None)
        if callable(close_context):
            await close_context()

    def offer_asr_health(self, observation: BrainInput) -> None:
        """System notices bypass a gate request already waiting in the input loop."""
        if self._closing:
            return
        task = asyncio.create_task(self._handle_asr_health(observation), name="interaction-asr-notice")
        self._asr_notice_tasks.add(task)
        task.add_done_callback(self._finish_asr_notice)

    def _finish_asr_notice(self, task: asyncio.Task[None]) -> None:
        self._asr_notice_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self.observability.emit("asr_notice_failed", data={"error": str(task.exception())})

    def _task_event(self, event) -> None:
        task = Task.model_validate({key: value for key, value in event.data.items() if key in Task.model_fields})
        if getattr(self, "reminder_event_routed", lambda event: False)(event) and task.purpose != "reply_turn":
            self._last_task_states[task.id] = task.state, task.message, task.pause_reason
            if task.state in TERMINAL_TASK_STATES:
                self._last_execution_text.pop(task.id, None)
            self._prune_review_queue()
            return
        if not getattr(self, "event_allowed", lambda *_: True)("task.state_changed", event):
            self._last_task_states[task.id] = task.state, task.message, task.pause_reason
            return
        self.observe_task(task)


    def _execution_event(self, event) -> None:
        if getattr(self, "reminder_event_routed", lambda event: False)(event):
            return
        if not getattr(self, "event_allowed", lambda *_: True)("task.execution_changed", event):
            return
        self.observe_execution(event.ref, event.data)

    def observe_task(self, task: Task) -> None:
        previous = self._last_task_states.get(task.id)
        current = (task.state, task.message, task.pause_reason)
        self._last_task_states[task.id] = current
        while len(self._last_task_states) > 128:
            self._last_task_states.pop(next(iter(self._last_task_states)))
        # Validate pending reviews against the current authoritative task.
        self._prune_review_queue()
        if task.purpose == "reply_turn":
            if task.state in TERMINAL_TASK_STATES:
                reply = self._reply_turn_answers.pop(task.id, "")
                if task.state == "completed":
                    self._queue_planned_reply(reply)
                elif task.state == "failed":
                    notice = _REPLY_TURN_FAIL_NOTICE
                    self._queue_planned_reply(f"{notice}{reply}" if reply else notice)
            return
        if task.state in TERMINAL_TASK_STATES:
            self._last_execution_text.pop(task.id, None)
            terminal_reason = f"task_review:{task.id}:terminal:{task.state}"
            discarded = self.dispatch.discard_environment(lambda source, reason:
                _pending_coalesce_key(source, reason) == f"task:{task.id}" and reason != terminal_reason)
            if discarded:
                self.observability.emit(
                    "interaction_queue_discarded", scope="interaction", session_id=task.session_id,
                    task_id=task.id,
                    data={"task_id": task.id, "count": discarded, "reason": terminal_reason},
                )
            # Every nonterminal -> terminal transition is a new fact. The
            # review's existing acknowledgement rule avoids repeating stop.
            if previous is not None and previous[0] not in TERMINAL_TASK_STATES:
                self._offer_task_review(task.id, f"terminal:{task.state}", front=True)
            return
        if task.state in {"queued", "running", "paused"} and (
            previous is None or previous[0] != task.state or previous[2] != task.pause_reason
        ):
            self._offer_task_review(
                task.id, f"state:{task.state}", front=task.state == "paused" and task.pause_reason == "blocked",
            )
            return
        if task.state == "running" and previous[1] != task.message:
            # Message-only change from an internal task status update is progress,
            # not a transition: labeled honestly instead of replaying the
            # running-state wake that reads as "the task just started".
            # Priority tweaks and other message-less mutations stay silent.
            self._offer_task_review(task.id, "progress")

    def _queue_planned_reply(self, text: str) -> None:
        if self._closing:
            return
        epoch = self._reply_turn_epoch
        async def deliver():
            if epoch == self._reply_turn_epoch and not self._closing:
                await self._deliver_planned_reply(text)
        job = asyncio.create_task(deliver(), name="interaction-planned-reply")
        self._reply_turn_deliveries.add(job)
        def finished(done):
            self._reply_turn_deliveries.discard(done)
            if not done.cancelled() and done.exception() is not None:
                logger.error("Planned reply failed: %s", done.exception())
        job.add_done_callback(finished)

    def observe_execution(self, task_id: str, snapshot: dict[str, Any]) -> None:
        """Wake for live execution changes, excluding internal cognitive calls."""

        task = self.task_board.get(task_id)
        if task is None or task.state != "running":
            return
        if str(snapshot.get("tool", "") or "") in _INTERNAL_EXECUTION_TOOLS:
            return
        text = str(snapshot.get("text", "") or "")
        previous = self._last_execution_text.get(task_id, "")
        self._last_execution_text[task_id] = text
        if not text or text == previous:
            return
        self._request_review(f"task_execution:{task_id}")



    def _offer_task_review(
        self,
        task_id: str,
        cause: str,
        *,
        front: bool = False,
    ) -> None:
        """Send a Task fact through Runtime's single review ingress."""
        self._request_review(
            f"task_review:{str(task_id or '').strip()}:{str(cause or 'state').strip()}"
        )

    async def _observation_loop(self) -> None:
        while not self._closing:
            observation = await self._subscription.get()
            if observation.metadata.get("system_origin") and observation.metadata.get("asr_health"):
                await self._handle_asr_health(observation)
                continue
            if observation.metadata.get("deferred"):
                # Runtime's priority gate blocked this input from dispatch; it
                # already entered context with its deferred marker.
                self.observability.emit(
                    "input_ignored",
                    scope="interaction",
                    session_id=observation.session_id,
                    data={
                        "input_id": observation.input_id,
                        "trigger": observation.trigger,
                        "reason": str(observation.metadata.get("deferred", {}).get("reason"))
                        if isinstance(observation.metadata.get("deferred"), dict)
                        else "deferred",
                    },
                )
                continue
            if observation.trigger in _USER_TRIGGERS:
                if _is_background(observation):
                    self.observability.emit(
                        "input_ignored",
                        scope="interaction",
                        session_id=observation.session_id,
                        data={
                            "input_id": observation.input_id,
                            "trigger": observation.trigger,
                            "reason": "background_or_not_directed",
                        },
                    )
                    continue
                observation = self._take_latest_user(observation)
                if _ECHO_DROP_ENABLED:
                    echo = self._echo.match(_input_text(observation))
                    if echo is not None:
                        self._gate_echo_drop(observation, echo)
                        continue
                if await self._handle_stop(observation):
                    continue
                self.dispatch.input_routing = True
                try:
                    if await self._held_back_while_busy(observation):
                        continue
                finally:
                    self.dispatch.input_routing = False
                if (
                    (
                        self._reminder_active_id
                        or self.dispatch.reminder_output_protected
                        or self._report_floor_held()
                    )
                    and observation.metadata.get("scheduling_type") != "priority_speech"
                ):
                    self._offer(observation, "user_input", user=True)
                    continue
                self._barge_in_sync(observation)
            elif observation.trigger == "frame":
                self._note_scene(observation)
                if self.dispatch.proactive_enabled and _is_decision_frame(observation):
                    self._offer(observation, _visual_wake_reason(observation))

    def _note_scene(self, observation: BrainInput) -> None:
        """Refresh the who-is-present summary from the newest frame: fresh
        detections only (tracker-held ghosts don't count, same contract as
        image dedup), at most three names, newest frame wins."""

        faces = _frame_faces(observation)
        if faces is None:
            return
        present = [
            face
            for face in faces
            if str(face.get("face_status") or "fresh") != "tracked"
        ]
        names = [
            str(face.get("display_name") or face.get("person_id") or "").strip()
            for face in present
        ]
        names = [name for name in names if name]
        if not present:
            self._last_scene = "画面在场：无人"
        elif names:
            shown = "、".join(names[:3])
            if len(names) > 3:
                shown += f"等{len(names)}人"
            self._last_scene = f"画面在场：{shown}"
        else:
            self._last_scene = f"画面在场：{len(present)}人（未识别）"
        self._last_scene_at = time.monotonic()

    def _scene_line(self) -> str:
        """The scene evidence for the gate, flagged stale past ~8s without
        a fresher frame."""

        if not self._last_scene:
            return ""
        age = time.monotonic() - self._last_scene_at
        if age >= 8.0:
            return f"{self._last_scene}（画面{int(age)}秒前）"
        return self._last_scene

    def _take_latest_user(self, current: BrainInput) -> BrainInput:
        """Collapse a queued speech burst to its newest input before the gate.

        Only the latest entry earns a gate call; older still-queued inputs are
        parked on the deferred board synchronously, without inference — a
        burst costs one gate round instead of one per utterance, so live
        commands never wait behind a backlog. A stop intent always wins the
        latest slot: stops are never parked. Fully synchronous, so the loop
        cannot be barged in on between draining and gating."""

        candidates = [current]
        for pending in self._subscription.drain_pending_user():
            if pending.metadata.get("system_origin") and pending.metadata.get("asr_health"):
                self._subscription.offer(pending)
            else:
                candidates.append(pending)
        latest = candidates[-1]
        for candidate in candidates:
            if candidate is not latest and is_stop(candidate):
                latest = candidate
        if len(candidates) > 1:
            # Bursts are absorbed silently: members park below, the kept input
            # routes on — no spoken ack. The coalescing is still surfaced for
            # the monitor as the burst signal.
            self.observability.emit(
                "burst_coalesced",
                scope="interaction",
                session_id=latest.session_id,
                data={"count": len(candidates), "kept": latest.input_id},
            )
        for older in candidates:
            if older is latest:
                continue
            if _ECHO_DROP_ENABLED:
                echo = self._echo.match(_input_text(older))
                if echo is not None:
                    self._gate_echo_drop(older, echo)
                    continue
            if _is_background(older):
                self.observability.emit(
                    "input_ignored",
                    scope="interaction",
                    session_id=older.session_id,
                    data={
                        "input_id": older.input_id,
                        "trigger": older.trigger,
                        "reason": "background_or_not_directed",
                    },
                )
                continue
            self._defer_input(older, "superseded_pre_gate")
        return latest

    async def run_turn(self, source: BrainInput | None, reason: str) -> None:
        """Run one semantic decision; Runtime owns the surrounding execution slot."""
        person_ids = {event["id"] for event in _person_events(source)}
        self._person_event_inflight.update(person_ids)
        # A stale/no-op review must never inherit the previous turn's speech
        # and accidentally settle a reminder or hold the playback floor.
        self._turn_spoken_text = ""
        self._turn_reminder_delivered = set()
        self._turn_reminder_action_succeeded = False
        self._turn_reminder_speech_attempted = False
        self._turn_condition_resolutions = []
        self._ordinary_visual_preempted = False
        cause = primary_cause(source, reason)
        occurrence_id = cause.partition(":")[2] if cause.startswith("reminder_review:") else ""
        occurrence_ids = tuple(dict.fromkeys([
            *([occurrence_id] if occurrence_id else []),
            *(source.metadata.get("reminder_occurrence_ids", ()) if source else ()),
        ]))
        if occurrence_id:
            self._reminder_active_id = occurrence_id
            self._reminder_active_ids.update(occurrence_ids)
            self._reminder_audio_interrupted = False
        decision_completed = False
        speaking_before = self._speaking_now()
        try:
            await self._decide(source, reason=reason)
            decision_completed = True
        finally:
            self._person_event_inflight.difference_update(person_ids)
            if decision_completed:
                self._person_event_done.update(dict.fromkeys(person_ids))
                while len(self._person_event_done) > 512:
                    self._person_event_done.pop(next(iter(self._person_event_done)))
                if (source is not None and person_ids and not self._turn_spoken_text
                        and (speaking_before or self._speaking_now())
                        and not source.metadata.get("person_recheck")):
                    self._defer_person_once(source, reason)
            if occurrence_id:
                self._reminder_last_attempt.update({item: time.monotonic() for item in occurrence_ids})
                while len(self._reminder_last_attempt) > 512:
                    self._reminder_last_attempt.pop(next(iter(self._reminder_last_attempt)))
                self._reminder_active_id = ""
                self._reminder_active_ids.difference_update(occurrence_ids)
                timed_ids = {row.id for row in self._reminders.pending()
                             if row.id in occurrence_ids and not row.source_event_id} if self._reminders else set()
                delivered_ids = tuple(item for item in occurrence_ids
                    if item in self._turn_reminder_delivered or item in timed_ids and decision_completed)
                if (
                    decision_completed and self._turn_spoken_text and delivered_ids
                    and self._reminders is not None
                    and not (self._agent_muted is not None and self._agent_muted())
                ):
                    self.dispatch.reminder_output_protected = True
                    asyncio.create_task(self._settle_reminder(delivered_ids))
                else:
                    self.dispatch.reminder_output_protected = False
                    if (decision_completed and not self._turn_spoken_text and self._reminders is not None
                            and not self._turn_reminder_speech_attempted):
                        for item in delivered_ids:
                            await self._reminders.delivered(item)
            if self._turn_condition_resolutions and self._reminders is not None:
                entries = tuple(self._turn_condition_resolutions)
                if decision_completed and self._turn_spoken_text:
                    delivery = asyncio.create_task(self._settle_condition_speech(entries), name="condition-delivery")
                    self._condition_deliveries.add(delivery)
                    delivery.add_done_callback(self._condition_delivery_finished)
                else:
                    await self._reminders.settle_conditions(entries, delivered=bool(
                        decision_completed and self._turn_reminder_action_succeeded
                        and not self._turn_reminder_speech_attempted))
            # Ambient pixels cannot starve inspection or invalidate the
            # heartbeat that cancelled them. Semantic events reset normally.
            if not _is_ordinary_visual_reason(reason):
                self._review_finished()
            if (
                decision_completed
                and _is_protected_review(reason, source)
                and self._turn_spoken_text
                and not (self._agent_muted is not None and self._agent_muted())
            ):
                # The outcome report keeps the floor through playback:
                # the next queued turn (usually the user input that
                # arrived mid-report) must not talk over it.
                self.dispatch.report_settling = True
                asyncio.create_task(self._settle_report())
            self._maybe_offer_recall_review()

    async def _settle_reminder(self, occurrence_ids) -> None:
        # The speak tool dispatches playback asynchronously. Keep the floor
        # until that playback ends; an explicit stop leaves the wake pending.
        await asyncio.sleep(0)
        while not self._closing:
            status = (self._agent_playback() or {}).get("status", "") if self._agent_playback else ""
            if not self._speaking_now() and status not in {"submitted", "generating", "playing", "tail"}:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0)
        interrupted = self._reminder_audio_interrupted
        if self._agent_playback is not None:
            playback = self._agent_playback() or {}
            if playback.get("status") and playback["status"] != "finished":
                interrupted = True
        self.dispatch.reminder_output_protected = False
        if not interrupted and not self._closing and self._reminders is not None:
            for occurrence_id in ([occurrence_ids] if isinstance(occurrence_ids, str) else occurrence_ids):
                await self._reminders.delivered(occurrence_id)
        self._review_finished()

    async def _settle_condition_speech(self, entries) -> None:
        # Capture this turn's playback identity; another output cannot confirm
        # a superseded condition delivery. pending remains visible meanwhile.
        ok = False
        try:
            original = dict(self._agent_playback() or {}) if self._agent_playback else {}
            while not self._closing:
                current = dict(self._agent_playback() or {}) if self._agent_playback else {}
                if not self._speaking_now() and current.get("status") not in {"submitted", "generating", "playing", "tail"}:
                    break
                await asyncio.sleep(0.05)
            playback = dict(self._agent_playback() or {}) if self._agent_playback else {}
            same = all(playback.get(key) == original.get(key) for key in ("id", "turn_id", "call_id", "speech_id") if original.get(key))
            ok = not self._closing and same and playback.get("status") == "finished"
        finally:
            await self._reminders.settle_conditions(entries, delivered=ok)

    def _condition_delivery_finished(self, task) -> None:
        self._condition_deliveries.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self.observability.emit("condition_delivery_failed", data={"error": str(task.exception())})

    async def _settle_report(self) -> None:
        # Same playback hold as reminders, minus the delivery settlement:
        # a spoken outcome report keeps the floor until it finishes playing.
        await asyncio.sleep(0)
        while not self._closing and self._speaking_now():
            await asyncio.sleep(0.05)
        self.dispatch.report_settling = False
        self._review_finished()

    def _report_floor_held(self) -> bool:
        """Whether a task-outcome report holds the floor: its review decision
        is still running, or its broadcast is still settling. An arriving user
        input queues behind the report instead of barging in."""

        if self.dispatch.report_settling:
            return True
        return (
            self.dispatch.active is not None
            and not self.dispatch.active.done()
            and _is_protected_review(self.dispatch.reason)
        )

    def _barge_in_sync(self, observation: BrainInput) -> None:
        """Latest user input wins: displace older user items, cancel the
        running turn (even mid-speech), then offer the new input — all without
        awaiting, so the fast loop can never pop a stale item in between.
        A running task-outcome review is the one exception: the input queues
        behind the report and the review is never cancelled.
        Audio stays untouched here: routing already cut the broadcast at
        submit time, and cutting again through a second await would only
        open a window in front of the displaced-and-offer sequence."""

        self._displace_queued_user()
        decision = self.dispatch.active
        if decision is not None and not decision.done():
            if _is_protected_review(self.dispatch.reason):
                self._offer(observation, "user_input", user=True)
                return
            self._defer_input(self.dispatch.source, "superseded")
            self.dispatch.interrupt("user_barge_in")
        self._offer(observation, "user_input", user=True)

    async def _cut_playback(self, reason: str) -> None:
        """The only barge-in audio cut, deferred to output time: a user turn
        cuts the running broadcast exactly when its own output speaks, so a
        silent outcome never mutes the robot."""

        if self._on_interrupt is not None:
            value = self._on_interrupt(reason)
            if hasattr(value, "__await__"):
                await value  # type: ignore[misc]

    async def _held_back_while_busy(self, observation: BrainInput) -> bool:
        """Tiered routing: fully idle arrivals, wake-name and push-to-talk
        skip the gate; other busy arrivals, including env-level turns, are
        judged by the gate (submit/defer/drop, failures still degrading to
        defer). Direct routing is logged like a gate attempt with its cause
        spelled out. Every submit — direct or judged — cuts the running
        broadcast at routing time: the user earned the floor, so the robot
        stops talking to listen instead of playing out its old answer."""

        running = self.task_board.current_running()
        path = self._direct_route(observation)
        if path is not None:
            await self._gate_direct(observation, running, path)
            await self._cut_playback(path)
            return False
        self._start_memory_prefetch(observation)
        action = await self._gate_route(observation, running)
        if action == "submit":
            await self._cut_playback("gate_submit")
            return False
        if action == "drop":
            self.observability.emit(
                "input_dropped",
                scope="interaction",
                session_id=observation.session_id,
                data={"input_id": observation.input_id, "reason": "gate_drop"},
            )
            return True
        self._defer_input(observation, "gated")
        return True

    def _speaking_now(self) -> bool:
        """Whether TTS is in flight per the runtime audio boundary — synthesis
        counts too, not just audible playback. A turn that already finished
        deciding keeps the runtime busy through this flag until its broadcast
        ends, so its answer cannot be cut by an idle-direct submit."""

        return self._agent_speaking is not None and bool(self._agent_speaking())

    def _defer_person_once(self, source: BrainInput, reason: str) -> None:
        for event in _person_events(source):
            key = (self._session_id(source), str(event.get("encounter_id") or ""))
            if key in self._person_rechecked or key in self._person_recheck_tasks:
                continue
            retry = replace(source, metadata={**source.metadata, "person_events": [event], "person_recheck": True})
            task = asyncio.create_task(self._recheck_person_after_speech(key, retry, reason),
                                       name="interaction-person-after-speech")
            self._person_recheck_tasks[key] = task

    async def _recheck_person_after_speech(self, key: tuple[str, str], source: BrainInput, reason: str) -> None:
        try:
            deadline = time.monotonic() + 30.0
            while not self._closing and time.monotonic() < deadline:
                presence = self.observations.person_presence(key[0])
                if not presence or not presence.get("available") or not any(
                        f.get("encounter_id") == key[1] for f in presence.get("faces", ())):
                    return
                if not self._speaking_now():
                    self._person_rechecked[key] = None
                    while len(self._person_rechecked) > 128:
                        self._person_rechecked.pop(next(iter(self._person_rechecked)))
                    self._offer(source, reason)
                    return
                await asyncio.sleep(0.1)
        finally:
            self._person_recheck_tasks.pop(key, None)

    def _prepare_task_deliveries(self, output: BrainOutput, context: InvocationContext) -> BrainOutput:
        calls = []
        blocked = False
        for call in output.tool_calls:
            if call.name == "speak" and call.arguments.get("delivery") is not None:
                delivery = call.arguments["delivery"]
                task_id = str(delivery.get("task_id") or "") if isinstance(delivery, dict) else ""
                try:
                    if self._agent_muted is not None and self._agent_muted():
                        raise ValueError("静音中，暂不交付转达内容。")
                    if self.output_deliveries is None:
                        raise ValueError("output state is not configured")
                    self.output_deliveries.reserve(call, context, self.task_board.get(task_id))
                except ValueError as exc:
                    blocked = True
                    self.observability.emit("task_delivery_suppressed", session_id=context.session_id,
                        turn_id=context.turn_id, task_id=task_id, data={"reason": str(exc)})
                    continue
            calls.append(call)
        if blocked:
            calls = [c for c in calls if not (c.name == "task_manage" and c.arguments.get("action") == "complete")]
        return replace(output, tool_calls=tuple(calls) or (ToolCall.create("silent", {}),))

    def _playing_text(self) -> str:
        """Current broadcast text for the gate: the runtime playback probe
        (cross-brain) wins; falls back to this brain's last spoken line."""

        if self._agent_playback is not None:
            try:
                text = str((self._agent_playback() or {}).get("text") or "")
                if text:
                    return text
            except Exception:
                pass
        return self._turn_spoken_text

    def _playing_origin(self) -> str:
        if self._agent_playback is not None:
            try:
                return str((self._agent_playback() or {}).get("origin") or "")
            except Exception:
                pass
        return ""

    def _direct_route(self, observation: BrainInput) -> str | None:
        """Label the gate-free path for an arrival, or None when the gate
        must judge it. A broadcast in flight counts as busy, unconditionally:
        even wake-name and push-to-talk must earn the floor through the gate,
        because submit is the one routing path that cuts the audio. Otherwise:
        calling the robot's name is addressed speech by definition and always
        submits; any running decision needs arbitration; a fully idle runtime — nothing
        running, nothing playing — needs no arbitration."""

        if self._speaking_now():
            return None
        if calls_robot_name(_input_text(observation)):
            return "wake_name"
        if str(observation.metadata.get("scheduling_type") or "") == "priority_speech":
            return "priority_speech"
        if self.dispatch.active is not None and not self.dispatch.active.done():
            return None
        if self.dispatch.users or self.dispatch.environment:
            return None
        if self.task_board.current_running() is None:
            return "idle_direct"
        return None

    def _deferred_gate_texts(self) -> tuple[str, ...]:
        return tuple(
            f"{item.text}（{_clock(item.ts)}）"
            for item in self._deferred.snapshot()
        )

    async def _gate_direct(
        self,
        observation: BrainInput,
        running: Task | None,
        path: str,
    ) -> None:
        """Pass-through routing: no LLM behind it, but recorded exactly like
        a gate attempt (same monitor interaction) with the deterministic
        cause spelled out — a routing decision without a log entry is
        invisible during calibration. The playback cut lives with the
        caller's submit handling, one rule for every routing path."""

        reason = _DIRECT_PATH_REASONS.get(path, path)
        self.observability.gate_call({
            "text": _input_text(observation),
            "busy": _busy_text(
                running,
                self.dispatch.source,
                self.dispatch.reason,
                self._playing_text(),
                self._speaking_now(),
                speaking_origin=self._playing_origin(),
            ),
            "deferred": self._deferred_gate_texts(),
            "action": "submit",
            "response_text": f"submit（{reason}）",
            "passthrough": path,
            "reason": reason,
            "latency_ms": 0,
            "messages": [],
            "session_id": observation.session_id,
            "input_id": observation.input_id,
            "trigger": observation.trigger,
            "source_timestamp_ms": observation.timestamp_ms,
        })
        self.observability.emit(
            "input_gated",
            scope="interaction",
            session_id=observation.session_id,
            data={
                "input_id": observation.input_id,
                "action": "submit",
                "path": path,
                "reason": reason,
            },
        )

    def _gate_echo_drop(self, observation: BrainInput, echo: EchoMatch) -> None:
        """Echo drop, recorded exactly like a gate attempt: the robot's own
        broadcast transcribed back through the microphone must never become a
        user turn, and the deterministic drop stays as auditable as a model
        judgment. Checked before stop handling and every routing path, so an
        echoed broadcast can neither trigger the stop fast path nor barge in
        on the turn that is still speaking."""

        reason = f"回声保护：与最近播报按序重合 {round(echo.ratio * 100)}%"
        self.observability.gate_call({
            "text": _input_text(observation),
            "busy": _busy_text(
                self.task_board.current_running(),
                self.dispatch.source,
                self.dispatch.reason,
                self._playing_text(),
                self._speaking_now(),
                speaking_origin=self._playing_origin(),
            ),
            "deferred": self._deferred_gate_texts(),
            "action": "drop",
            "response_text": f"drop（{reason}）",
            "passthrough": "echo",
            "reason": reason,
            "latency_ms": 0,
            "messages": [],
            "session_id": observation.session_id,
            "input_id": observation.input_id,
            "trigger": observation.trigger,
            "source_timestamp_ms": observation.timestamp_ms,
        })
        self.observability.emit(
            "input_dropped",
            scope="interaction",
            session_id=observation.session_id,
            data={
                "input_id": observation.input_id,
                "reason": "echo_of_recent_output",
                "ratio": echo.ratio,
                "matched_output": echo.text,
            },
        )

    async def _gate_route(self, observation: BrainInput, running: Task | None) -> str:
        if self._gate is None:
            return "defer"
        started = time.perf_counter()
        action = await self._gate.route(
            _input_text(observation),
            busy=_busy_text(
                running,
                self.dispatch.source,
                self.dispatch.reason,
                self._playing_text(),
                self._speaking_now(),
                speaking_origin=self._playing_origin(),
            ),
            deferred=self._deferred_gate_texts(),
            scene=self._scene_line(),
            recent=self._last_exchange,
            on_result=lambda record: self.observability.gate_call({
                **record,
                "session_id": observation.session_id,
                "input_id": observation.input_id,
                "trigger": observation.trigger,
                "source_timestamp_ms": observation.timestamp_ms,
            }),
        )
        self.observability.emit(
            "input_gated",
            scope="interaction",
            session_id=observation.session_id,
            data={
                "input_id": observation.input_id,
                "action": action,
                "latency_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return action

    def _displace_queued_user(self) -> None:
        for source, _ in self.dispatch.drain_users():
            self._defer_input(source, "superseded")

    def _start_memory_prefetch(self, observation: BrainInput) -> None:
        """Warm the same Runtime snapshot that every subsequent trigger reads."""
        if self._views is None:
            return
        query = interaction_query(
            observation,
            str(observation.trigger or "manual"),
            default_session_id=self._default_session_id,
        )
        self._views.prefetch_interaction_memory(query=query)

    def _cancel_memory_prefetch(self) -> None:
        if self._memory_prefetch is None:
            return
        _, task = self._memory_prefetch
        self._memory_prefetch = None
        if not task.done():
            task.cancel()

    def _take_memory_prefetch(self, source: BrainInput | None) -> Any | None:
        """Hand the in-flight prefetch to the turn it belongs to; a stale one
        (different input reached the slot first) is cancelled and dropped."""

        if self._memory_prefetch is None:
            return None
        input_id, task = self._memory_prefetch
        self._memory_prefetch = None
        if source is None or source.input_id != input_id:
            if not task.done():
                task.cancel()
            return None
        return task

    def _defer_input(self, source: BrainInput | None, cause: str) -> None:
        """Park a user input on the runtime deferred board (env wakes carry
        no text, so they only emit the event)."""

        self._review_fired = False
        text = _input_text(source)
        if text:
            dropped = self._deferred.add(
                source.input_id if source is not None else "",
                text,
                cause,
                source=source,
            )
            if dropped is not None:
                self.observability.emit(
                    "deferred_dropped",
                    scope="interaction",
                    session_id=self._default_session_id,
                    data={"input_id": dropped.input_id, "size": len(self._deferred)},
                )
                # Full board is the burst signal now: flush it through a
                # recall review instead of talking over the user. The wake
                # queues as an env turn, so the live input keeps the floor.
                self._maybe_offer_recall_review()
        self.observability.emit(
            "input_deferred",
            scope="interaction",
            session_id=self._session_id(source),
            data={
                "input_id": source.input_id if source is not None else "",
                "reason": cause,
                "size": len(self._deferred),
            },
        )

    def _clear_deferred(self, entries: tuple[Any, ...] | None = None) -> None:
        count = self._deferred.clear(entries)
        if count:
            self.observability.emit(
                "recall_review_cleared",
                scope="interaction",
                session_id=self._default_session_id,
                data={"count": count},
            )
        self._review_fired = False

    def _maybe_offer_recall_review(self) -> None:
        """One recall wake per board generation, independent of task
        execution: the review turn judges and clears the whole board while
        a task may still be running, so deferred inputs are never re-queued
        item by item. A cancelled review retries after the next turn."""

        if self._closing or self._review_fired:
            return
        if not len(self._deferred):
            return
        if any("recall_review" in review_causes(source, pending)
               for source, pending in self.dispatch.environment):
            return
        self._review_fired = True
        self._request_review("recall_review")


    def set_memory_result_ack(self, callback: Callable[[str, int], Any] | None) -> None:
        self._memory_result_ack = callback

    def notify_memory_result(self, payload: dict[str, Any]) -> bool:
        """A committed user request gets one ordinary queued review, never preemption."""
        if self._closing:
            return False
        from main_agent.contracts import MediaValue
        import json
        timestamp = int(time.time() * 1000)
        request_id = str(payload.get("request_id") or "")
        source = BrainInput(input_id="memory-result:" + request_id,
            session_id=str(payload.get("session_id") or self._default_session_id),
            embodiment_id="runtime", timestamp_ms=timestamp, trigger="manual",
            text=MediaValue("memory-result:" + request_id, timestamp, json.dumps(payload, ensure_ascii=False)),
            image=None, audio=None, metadata={"memory_result": True, "system_origin": True,
                "memory_request_id": request_id, "memory_request_revision": int(payload.get("revision") or 0)})
        self._request_review("memory_result:" + request_id, source)
        return True

    def prepare_reminder(self, occurrence: ReminderOccurrence) -> tuple[BrainInput | None, str] | None:
        source = self._reminder_sources.pop(occurrence.id, None)
        if self._reminders is None or not any(row.id == occurrence.id for row in self._reminders.pending()):
            return None
        if source is not None and self._review_scheduler is not None:
            if review_data(source):
                return self._review_scheduler.prepare(source), "review"
            return source, f"reminder_review:{occurrence.id}"
        if source is not None:
            return source, f"reminder_review:{occurrence.id}"
        reminder = self._reminders.get(occurrence.reminder_id)
        if reminder is None or reminder.status != "active":
            return None
        from main_agent.contracts import MediaValue
        # This enters the existing high-priority reminder lane directly, without
        # pretending a live user spoke or passing through the speech gate.
        source = BrainInput(input_id="timer:" + occurrence.id, session_id=reminder.session_id,
            embodiment_id="runtime", timestamp_ms=occurrence.source_timestamp_ms or occurrence.fired_at_ms,
            trigger="manual", text=MediaValue("timer:" + occurrence.id,
                occurrence.source_timestamp_ms or occurrence.fired_at_ms, reminder.text), image=None, audio=None,
            metadata={"system_origin": True, "scheduling_type": "protected", "timed_reminder": {
                "reminder_id": reminder.id, "scheduled_at_ms": occurrence.source_timestamp_ms or occurrence.fired_at_ms,
                "text": reminder.text}})
        return source, f"reminder_review:{occurrence.id}"

    def prepare_turn(self, source: BrainInput | None, reason: str) -> tuple[BrainInput | None, str] | None:
        """Validate semantic evidence after Runtime selects an environment wake."""
        events = _person_events(source)
        presence = self.observations.person_presence(self._session_id(source)) if events else None
        if presence is not None:
            visible = {face.get("encounter_id") for face in presence.get("faces", ())}
            events = [event for event in events if event.get("encounter_id") in visible]
            if not events:
                self._emit_queue_drop(source, "person_no_longer_visible", reason, "env", len(self.dispatch.environment))
                return None
            source = replace(source, metadata={**source.metadata, "person_events": events})
        if self._ordinary_visual_is_stale(source, reason):
            return None
        if _is_ordinary_visual_reason(reason) and self._ordinary_visual_busy():
            self._emit_queue_drop(source, "ordinary_visual_busy", reason, "env", len(self.dispatch.environment))
            return None
        if review_data(source):
            source = self._refresh_review(source)
            if source is None:
                return None
        if self._execution_wake_is_stale(reason):
            return None
        return source, reason

    def _execution_wake_is_stale(self, reason: str) -> bool:
        if reason.startswith("task_review:"):
            parts = reason.split(":", 2)
            if len(parts) == 3 and parts[2] in {"running_idle", "paused_idle"}:
                task = self.task_board.review_focus()
                expected = parts[2].removesuffix("_idle")
                return task is None or task.id != parts[1] or task.state != expected
        if not reason.startswith("task_execution:"):
            return False
        task = self.task_board.get(reason.partition(":")[2])
        return task is None or task.state != "running"

    async def _deliver_planned_reply(self, text: str) -> None:
        """Play the answer prepared before a posture turn, without another LLM call."""
        text = str(text or "").strip()
        body, _ = split_speech_text(text)
        speak = getattr(self._speech_output, "speak", None)
        if not body or speak is None:
            return
        epoch = self._reply_turn_epoch
        if epoch != self._reply_turn_epoch:
            return
        self._turn_spoken_text = body
        self.dispatch.last_spoken_reason = "reply_turn"
        self._reply_turn_speaking = True
        try:
            if epoch != self._reply_turn_epoch:
                return
            result = speak(text, origin="interaction", turn_id=self.dispatch.turn_id,
                           on_start=self._echo.note_output)
            if hasattr(result, "__await__"):
                await result
        finally:
            self._reply_turn_speaking = False

    def _valid_review_cause(self, cause: str) -> bool:
        if self._is_speaker_turn_review(cause):
            return False
        if cause.startswith("task_execution:"):
            return not self._execution_wake_is_stale(cause)
        if cause.startswith("task_review:"):
            parts = cause.split(":", 2)
            if len(parts) != 3:
                return False
            task = self.task_board.get(parts[1])
            detail = parts[2]
            if detail.startswith("terminal:"):
                return task is None or task.state == detail.partition(":")[2]
            if task is None or task.state in TERMINAL_TASK_STATES:
                return False
            if detail.startswith("state:"):
                return task.state == detail.partition(":")[2]
            if detail == "progress":
                return task.state == "running"
            return not self._execution_wake_is_stale(cause)
        if cause == "recall_review":
            return bool(len(self._deferred))
        if cause.startswith("reminder_review:"):
            occurrence_id = cause.partition(":")[2]
            return self._reminders is not None and any(
                row.id == occurrence_id for row in self._reminders.pending()
            )
        if self._review_scheduler is not None:
            return self._review_scheduler.valid_cause(cause)
        return True

    def _refresh_review(self, source: BrainInput) -> BrainInput | None:
        if self._review_scheduler is not None and self._review_scheduler.stale(source):
            return None
        data = review_data(source)
        causes = [cause for cause in review_causes(source) if self._valid_review_cause(cause)]
        if not causes:
            return None
        source = replace(source, metadata={**source.metadata,
            "runtime_review": {**data, "causes": causes}})
        return self._review_scheduler.prepare(source) if self._review_scheduler else source

    def _prune_review_queue(self) -> None:
        def refresh(source, reason):
            if review_data(source):
                source = self._refresh_review(source)
                if source is None:
                    return None
            return source, reason
        self.dispatch.refresh_environment(refresh)

    async def _decide(self, source: BrainInput | None, *, reason: str) -> None:
        self._turn_spoken_text = ""
        if self._ordinary_visual_is_stale(source, reason):
            return
        runtime_review = bool(review_data(source))
        if runtime_review:
            source = self._refresh_review(source)
            if source is None:
                return
        public_reason = "review" if runtime_review else reason
        reason = primary_cause(source, reason)
        if self._execution_wake_is_stale(reason):
            return
        scheduling_type = (
            "protected" if reason.startswith("reminder_review:") else _scheduling_of(source)
        )
        session_id = self._session_id(source)
        turn = self.observability.begin_turn(
            scope="interaction",
            session_id=session_id,
            source=(
                "user"
                if source is not None and source.trigger in _USER_TRIGGERS and not runtime_review
                else "env"
            ),
            trigger="review" if runtime_review else source.trigger if source is not None else "runtime",
            reason=public_reason,
            source_timestamp_ms=source.timestamp_ms if source is not None else 0,
            input_data={
                "runtime_review": dict(review_data(source)),
                "trigger_priority": _pending_priority(source, public_reason)
                    if runtime_review or source is None or source.trigger not in _USER_TRIGGERS else None,
                "frame_change_reason": _frame_trigger_metadata(source).get("frame_change_reason", ""),
                "visual_event_id": _frame_trigger_metadata(source).get("visual_event_id", ""),
                "visual_call_id": _frame_trigger_metadata(source).get("visual_call_id", ""),
                "reminder_occurrence_ids": source.metadata.get("reminder_occurrence_ids", []) if source else [],
                "person_events": _person_events(source),
                "primary_reason": reason,
                "memory_change": source.metadata.get("memory_change") if source is not None else None,
                "input_id": source.input_id if source is not None else "",
                "text": (
                    str(source.text.value or "").strip()
                    if source is not None and source.text is not None
                    else ""
                ),
                "frame_ref": (
                    source.image.id
                    if source is not None and source.image is not None
                    else ""
                ),
                "speech_start_timestamp_ms": (
                    source.metadata.get("speech_start_timestamp_ms")
                    if source is not None else None
                ),
                "speech_end_timestamp_ms": (
                    source.metadata.get("speech_end_timestamp_ms")
                    if source is not None else None
                ),
                "asr_final_timestamp_ms": (
                    source.metadata.get("asr_final_timestamp_ms")
                    if source is not None else None
                ),
                "scheduling_type": (
                    source.metadata.get("scheduling_type", "")
                    if source is not None else ""
                ),
                "capture_id": (
                    source.metadata.get("capture_id", "")
                    if source is not None else ""
                ),
                "correlation_id": (
                    source.metadata.get("correlation_id", "")
                    if source is not None else ""
                ),
                "inject_kind": (
                    source.metadata.get("inject_kind", "")
                    if source is not None else ""
                ),
                "retention": (
                    source.metadata.get("retention", "durable")
                    if source is not None else "durable"
                ),
            },
        )
        outcomes = []
        self.dispatch.note_turn(turn.id, source, reason, scheduling_type)
        follow_up_tools = False
        retained_visual: BrainInput | None = None
        llm_dispatched = False
        active_stream: StreamingReply | None = None
        from_user = (source is not None and source.trigger in _USER_TRIGGERS and not runtime_review
                     and reason != "tool_results_ready")
        reviewed_deferred = self._deferred.snapshot() if runtime_review or reason == "recall_review" else ()
        try:
            context_started = time.perf_counter()
            context = await self.context.build(
                source,
                reason=public_reason,
            )
            if not runtime_review and self._execution_wake_is_stale(reason):
                raise asyncio.CancelledError("task_execution_obsolete")
            if runtime_review:
                if self._review_scheduler is not None and self._review_scheduler.stale(source):
                    raise asyncio.CancelledError("review_obsolete")
                causes = review_causes(source)
                valid = [cause for cause in causes if self._valid_review_cause(cause)]
                if tuple(valid) != causes:
                    if valid:
                        self._offer(replace(source, metadata={**source.metadata,
                            "runtime_review": {**review_data(source), "causes": valid}}), "review")
                    raise asyncio.CancelledError("review_obsolete")
            if context.current_frames:
                retained_visual = context.current_frames[-1]
            self.observability.context_built(
                turn,
                messages=context.messages,
                manifest=context.manifest,
                duration_ms=(time.perf_counter() - context_started) * 1000,
            )
            source_text = (
                str(source.text.value or "").strip()
                if source is not None and source.text is not None
                else ""
            )
            source_ts = int(source.metadata.get("speech_start_timestamp_ms") or source.timestamp_ms) if source is not None else 0
            from main_agent.memory.inputs import freeze_source
            source_snapshots = tuple(source.source_snapshots) if source is not None else ()
            if not source_snapshots and source is not None and from_user:
                source_snapshots = (freeze_source(source, context.current_frames),)
            if reviewed_deferred:
                source_snapshots = tuple(snapshot for item in reviewed_deferred
                    if item.source is not None for snapshot in (
                        item.source.source_snapshots or (freeze_source(item.source),)))
            unique_source = source_snapshots[0] if len(source_snapshots) == 1 else None
            invocation = InvocationContext(
                scope="interaction",
                session_id=session_id,
                turn_id=turn.id,
                source_timestamp_ms=(
                    unique_source.source_timestamp_ms if unique_source else
                    int(source.metadata.get("speech_start_timestamp_ms") or source.timestamp_ms or 0)
                    if source is not None
                    else 0
                ),
                input_text=unique_source.input_text if unique_source else source_text,
                source_frame_refs=unique_source.source_frame_refs if unique_source else (),
                source_input_id=unique_source.source_input_id if unique_source else "",
                source_snapshot_ref=unique_source.source_snapshot_ref if unique_source else "",
                source_snapshots=source_snapshots,
                record_history=(
                    source is None
                    or str(source.metadata.get("retention") or "durable") != "turn"
                ),
            )
            decision_context = context
            tool_correction_used = False
            object_continuation = False
            cognitive_rounds = 0
            task_receipt_followup = False
            task_receipt_spoken: tuple[str, ...] = ()
            final_answer_error = None
            round_limit_error = None
            while True:
                cognitive_rounds += 1
                final_answer_only = cognitive_rounds > 4
                if final_answer_only:
                    if not object_continuation or not from_user:
                        break
                    failures = [str(result.content)[:300] for outcome in outcomes
                                for result in outcome.results if result.status == "failed"]
                    if failures:
                        round_limit_error = RuntimeError("object_query_round_limit: " + "; ".join(failures))
                    decision_context = replace(decision_context, final_answer_only=True,
                        messages=(*decision_context.messages, LLMMessage(role="user", content=(
                            "本轮物品查询已达到工具轮数上限。现在只调用一次 speak 回答用户，不能再查询或执行其他工具。"
                            "依据已返回的可靠证据回答；查询失败、覆盖不足或范围不符时，明确说明暂时无法确认。"
                            "不能把无记录或失败说成没有看到、数量为零；不能把观察条数当作不同物品数，"
                            "不能把部分证据说成完整结果，也不能承诺未经安排的后台重试。"))))
                invocation = replace(invocation, decision_context={
                    "person_presence": self.observations.person_presence(session_id)})
                llm_started = time.perf_counter()
                llm_dispatched = True
                streamed_results: dict[str, ToolResult] = {}
                active_stream = None
                planned_reply = ""
                posture = None
                if (from_user and cognitive_rounds == 1 and not task_receipt_followup
                        and self._speaker_turn_policy is not None):
                    posture = self._speaker_turn_policy.decide()
                    logger.info(
                        "Speaker turn gate: turn=%s reason=%s angle_deg=%s sample_age_ms=%s",
                        posture.turn,
                        posture.reason,
                        posture.angle_deg,
                        posture.sample_age_ms,
                    )
                    self.observability.emit(
                        "speaker_turn_gate",
                        scope="interaction",
                        session_id=session_id,
                        data={
                            "turn": posture.turn,
                            "reason": posture.reason,
                            "angle_deg": posture.angle_deg,
                            "sample_age_ms": posture.sample_age_ms,
                        },
                    )
                posture_turn = bool(posture is not None and posture.turn)
                try:
                    # Delivery metadata must be validated before any audio can
                    # escape. A reply turn also waits so the saved answer is
                    # not spoken before the posture move. Other idle dialogue
                    # keeps its existing streaming.
                    validate_speech = bool(_person_events(source) or any(
                        task.state not in {"failed", "cancelled"} for task in self.task_board.snapshot()))
                    if (self._speech_output is not None
                        and getattr(self.decision, "streaming_enabled", False)
                        and not task_receipt_followup
                        and not validate_speech
                        and not posture_turn):
                        active_stream = StreamingReply(
                            self._speech_output, started_at=llm_started, echo=self._echo,
                            before_start=self._cut_playback if from_user else None,
                            on_started=lambda: setattr(self.dispatch, "last_spoken_reason", reason),
                        )
                        response = await self.decision.decide(decision_context, on_speech_delta=active_stream.append)
                        streamed_results = await active_stream.finish(response)
                    else:
                        response = await self.decision.decide(decision_context)
                except Exception as exc:
                    self.observability.llm_finished(
                        turn,
                        messages=decision_context.messages,
                        response=None,
                        duration_ms=(time.perf_counter() - llm_started) * 1000,
                        error=exc,
                    )
                    if not final_answer_only:
                        raise
                    final_answer_error = exc
                    response = None
                else:
                    self.observability.llm_finished(
                        turn,
                        messages=decision_context.messages,
                        response=response,
                        duration_ms=(time.perf_counter() - llm_started) * 1000,
                    )
                output = (_drop_conflicting_silent(parse_llm_response(response))
                          if response is not None else BrainOutput(text="", tool_calls=()))
                output = self._prepare_task_deliveries(output, invocation)
                if task_receipt_followup:
                    # Validate the short receipt acknowledgement before audio
                    # dispatch, including when the provider supports streaming.
                    output = replace(output, tool_calls=tuple(
                        call for call in output.tool_calls
                        if call.name != "speak" or split_speech_text(call.arguments.get("text"))[0] not in task_receipt_spoken
                    ))
                if (
                    posture_turn
                    and len(output.tool_calls) == 1
                    and output.tool_calls[0].name == "speak"
                ):
                    # Interaction already judged that this utterance needs a
                    # spoken answer. The posture decision stays here; Task only
                    # executes the turn and this service plays the saved answer.
                    planned_reply = str(
                        output.tool_calls[0].arguments.get("text") or ""
                    ).strip()
                    output = BrainOutput(
                        text="",
                        tool_calls=(ToolCall.create("task_create", {
                            "content": "加载 builtin:face_uwb，执行一次转身；不要讲话。",
                            "purpose": "reply_turn",
                            "origin": "user",
                        }),),
                    )
                if any(call.name == "task_create" and call.arguments.get("purpose") == "reply_turn"
                       for call in output.tool_calls):
                    # Native calls may include an acknowledgement even when
                    # the prompt says silent. Do not dispatch it before motion.
                    output = BrainOutput(output.text, tuple(
                        call for call in output.tool_calls if call.name != "speak"
                    ))
                if final_answer_only:
                    calls = output.tool_calls
                    if (len(calls) != 1 or calls[0].name != "speak"
                        or not str(calls[0].arguments.get("text") or "").strip()):
                        # Enforce the answer-only boundary even if a provider
                        # ignores the tool schema. No fifth query is executed.
                        final_answer_error = final_answer_error or RuntimeError("object_query_final_answer_missing")
                        output = BrainOutput(text="", tool_calls=(ToolCall.create("speak", {
                            "text": "这次查询没能得出可靠结论，暂时无法确认你问的结果。"}),))
                if not output.tool_calls:
                    # Bare text is a silent decision in disguise — the model
                    # sometimes writes "silent" (or any deliberation) instead
                    # of calling the tool. Normalize to the call so the round
                    # is protocol history and never an uttered brain_text
                    # line the next turn would imitate.
                    output = BrainOutput(
                        text="",
                        tool_calls=(ToolCall.create("silent", {}),),
                    )
                if from_user and not streamed_results and any(
                    call.name == "speak" and split_speech_text(call.arguments.get("text"))[0]
                    and not split_speech_text(call.arguments.get("text"))[1] for call in output.tool_calls
                ):
                    # Fallback preemption point: routing already cut the
                    # broadcast at submit, but a later broadcast (pace ack,
                    # task report) may have started since — the user's own
                    # answer still takes the floor back.
                    await self._cut_playback("user_barge_in")
                if streamed_results:
                    outcome = await self.control.handle_output(output, invocation, streamed_results=streamed_results)
                else:
                    outcome = await self.control.handle_output(output, invocation)
                outcomes.append(outcome)
                self._turn_reminder_speech_attempted |= any(call.name == "speak" for call in outcome.output.tool_calls)
                self._turn_reminder_action_succeeded |= any(
                    result.status == "completed" and call.name in {
                        "take_note", "task_create", "task_manage", "mission_create", "mission_update",
                        "mission_manage", "event_publish", "stop"}
                    and (call.name != "task_create" or isinstance(result.content, dict)
                         and bool(result.content.get("id")) and result.content.get("created") is not False)
                    for call, result in zip(outcome.output.tool_calls, outcome.results, strict=True))
                self._turn_reminder_delivered.update(
                    str(result.content.get("occurrence_id"))
                    for call, result in zip(outcome.output.tool_calls, outcome.results, strict=True)
                    if call.name == "reminder_resolve" and result.status == "completed"
                    and isinstance(result.content, dict) and result.content.get("outcome") == "delivered")
                self._turn_condition_resolutions.extend(
                    result.content for call, result in zip(outcome.output.tool_calls, outcome.results, strict=True)
                    if call.name == "reminder_resolve" and result.status == "completed"
                    and isinstance(result.content, dict) and result.content.get("outcome") == "pending"
                    and result.content.get("recorded"))
                active_stream = None
                # Only a speak call is audible, so the normalized silent round
                # ends the turn without a voice for every trigger kind.
                spoken = [
                    split_speech_text(call.arguments.get("text"))[0]
                    for call, result in zip(outcome.output.tool_calls, outcome.results, strict=True)
                    if call.name == "speak" and result.status == "completed"
                ]
                if spoken and spoken[-1]:
                    self._turn_spoken_text = spoken[-1]
                    self.dispatch.last_spoken_reason = reason
                calls = outcome.output.tool_calls
                skipped_turn = any(
                    call.name == "task_create" and call.arguments.get("purpose") == "reply_turn"
                    and isinstance(result.content, dict) and result.content.get("status") == "skipped"
                    for call, result in zip(calls, outcome.results, strict=True)
                )
                if skipped_turn:
                    await self._deliver_planned_reply(planned_reply)
                    break
                created_reply_id = next((
                    str(result.content.get("id") or "")
                    for call, result in zip(calls, outcome.results, strict=True)
                    if call.name == "task_create" and call.arguments.get("purpose") == "reply_turn"
                    and result.status == "completed" and isinstance(result.content, dict)
                    and result.content.get("id")
                ), "")
                if created_reply_id:
                    if planned_reply:
                        self._reply_turn_answers[created_reply_id] = planned_reply
                    # The saved answer is spoken when the posture task finishes.
                    break
                if final_answer_only:
                    if not spoken or not spoken[-1]:
                        final_answer_error = final_answer_error or RuntimeError("object_query_final_answer_failed")
                    break
                if not calls:
                    break
                unavailable = any(
                    result.status == "failed"
                    and isinstance(result.content, dict)
                    and result.content.get("error") == "tool_not_available"
                    for result in outcome.results
                )
                if unavailable:
                    # Return the rejection to the model, including successful
                    # sibling calls, so it can correct itself without replaying
                    # their effects. One correction prevents an invalid-call loop.
                    if tool_correction_used:
                        break
                    tool_correction_used = True
                    decision_context = await self.context.with_tool_results(decision_context,
                        tuple(zip(calls, outcome.results, strict=True))
                    )
                    continue
                names = {call.name for call in calls}
                if (names & {"task_create", "mission_create", "reminder_create"} and not task_receipt_followup
                        and names <= {"task_create", "mission_create", "reminder_create", "speak", "silent"}):
                    task_receipt_followup = True
                    task_receipt_spoken = tuple(spoken)
                    decision_context = await self.context.with_tool_results(decision_context,
                        tuple(zip(calls, outcome.results, strict=True)))
                    already_said = "\n".join(spoken) or "无"
                    decision_context = replace(decision_context, messages=(
                        *decision_context.messages, LLMMessage(role="user", content=(
                            "创建回执已返回。Task 按 submission 说明已启动、已排队或失败；"
                            "Mission/Reminder 只有创建成功才说明已登记。失败时说明或修正，不得声称已经开始。\n"
                            f"创建任务时已播报：{already_said}\n"
                            "只补充回执新增的信息，不重复接受任务、任务目标或已说过的话。"
                            "如果已说明该提交状态，调用 silent，让当前播报继续。"
                            "已启动不代表设备动作已经执行。不要再次创建相同事项。"
                        ))))
                    continue
                # Only cognitive rounds continue the turn: either cognitive
                # tools alone, or a filler speak batched with them. A lone
                # speak is always the final answer and ends the turn.
                names = {call.name for call in calls}
                if not names <= {
                    "speak", "catalog_list", "memory_search", "take_note",
                    "skill_search", "skill_load", "task_create",
                }:
                    break
                if not names & {
                    "catalog_list", "memory_search", "take_note",
                    "skill_search", "skill_load",
                }:
                    break
                object_continuation = object_continuation or any(
                    call.name in {"memory_search", "take_note"}
                    for call in calls
                )
                # Object evidence stays in the originating turn; other tools
                # retain the upstream queued follow-up behavior.
                if not object_continuation and names & {"memory_search", "take_note"}:
                    follow_up_tools = True
                    break
                decision_context = await self.context.with_tool_results(decision_context,
                    tuple(zip(calls, outcome.results, strict=True))
                )
        except asyncio.CancelledError as exc:
            if active_stream is not None:
                partial = await active_stream.abort(
                    "review_preempts_visual_frame" if self._ordinary_visual_preempted else "decision_cancelled"
                )
                if partial and not self._ordinary_visual_preempted:
                    call = ToolCall.create("speak", {"text": partial})
                    outcomes.append(await self.control.handle_output(
                        BrainOutput(text="", tool_calls=(call,)), invocation,
                        streamed_results={call.id: ToolResult(call.id, "cancelled", {"submitted_text": partial, "partial": True})},
                    ))
            self.observability.finish_turn(
                turn,
                outcomes=tuple(outcomes),
                status="cancelled",
                cancellation_reason=self.dispatch.interrupt_reason or str(exc) or "decision_cancelled",
            )
            if "recall_review" in review_causes(source, reason):
                # Preempted review: the pool survives and retries later.
                self._review_fired = False
            raise
        except Exception as exc:
            salvaged_speech = False
            if active_stream is not None:
                partial = await active_stream.abort("llm_stream_failed")
                if partial:
                    salvaged_speech = True
                    call = ToolCall.create("speak", {"text": partial})
                    outcomes.append(await self.control.handle_output(
                        BrainOutput(text="", tool_calls=(call,)), invocation,
                        streamed_results={call.id: ToolResult(call.id, "failed", {"submitted_text": partial, "partial": True, "error": str(exc)})},
                    ))
            if isinstance(exc, StreamParseError) and not salvaged_speech:
                # Unusable model output (e.g. finish_reason='length' after the
                # collector's own retry). Degrade to a silent call whose tool
                # result carries the error instead of failing the turn: text-
                # only sessions (asr/tts disabled) must record the failure
                # without blocking downstream pipelines.
                call = ToolCall.create("silent", {})
                outcomes.append(await self.control.handle_output(
                    BrainOutput(text="", tool_calls=(call,)), invocation,
                    streamed_results={call.id: ToolResult(call.id, "completed", {
                        "degraded": "llm_stream_incomplete", "error": str(exc)})},
                ))
                self.observability.finish_turn(turn, outcomes=tuple(outcomes))
                return
            self.observability.finish_turn(
                turn,
                outcomes=tuple(outcomes),
                status="failed",
                error=exc,
            )
            raise
        else:
            self.observability.finish_turn(turn, outcomes=tuple(outcomes),
                status="failed" if final_answer_error else "partial" if round_limit_error else "completed",
                error=final_answer_error or round_limit_error)
            if follow_up_tools:
                continuation = source
                if continuation is None:
                    continuation = BrainInput(input_id="continuation:" + turn.id,
                        session_id=session_id, embodiment_id="runtime", timestamp_ms=source_ts,
                        trigger="manual", text=None, image=None, audio=None,
                        source_snapshots=source_snapshots)
                elif not continuation.source_snapshots:
                    continuation = replace(continuation, source_snapshots=source_snapshots)
                self._request_review("tool_results_ready", continuation)
            elif (receipt_key := _memory_result_key(source)) and callable(self._memory_result_ack):
                acknowledged = self._memory_result_ack(*receipt_key)
                if hasattr(acknowledged, "__await__"):
                    await acknowledged
            if reviewed_deferred or "recall_review" in review_causes(source, reason):
                self._clear_deferred(reviewed_deferred)
            if (
                from_user
                and self._turn_spoken_text
                and (
                    source is None
                    or str(source.metadata.get("retention") or "durable") != "turn"
                )
            ):
                self._last_exchange = _exchange_line(
                    _input_text(source), self._turn_spoken_text
                )
        finally:
            if self.output_deliveries is not None:
                self.output_deliveries.abandon_pending(turn.id)
            if llm_dispatched and retained_visual is not None:
                self.observations.retain_visual(retained_visual)

    async def _handle_asr_health(self, observation: BrainInput) -> None:
        health = observation.metadata["asr_health"]
        outage_id = str(health.get("outage_id") or "")
        if health.get("status") in {"ready", "recognized"}:
            if health.get("recognition_pending"):
                return
            notice_key = f"ready:{outage_id}"
            if notice_key in self._asr_announced_outages:
                return
            self._asr_announced_outages.append(notice_key)
            await self._report_state_change(
                key="asr", status="recovered", reason=str(health.get("reason") or "reconnected"),
                message="语音识别已恢复", severity="info", active=False,
                already_announced=True,
            )
            return
        if health.get("status") != "failed" or not outage_id or outage_id in self._asr_announced_outages:
            return
        self._asr_announced_outages.append(outage_id)
        text = "语音识别正在重试中"
        self.observability.emit("asr_notice", session_id=observation.session_id,
                                data={"status": "retrying", "message": text, "outage_id": outage_id})
        await self._report_state_change(
            key="asr", status="retrying", reason=str(health.get("reason") or "reconnect_failed"),
            message=text, severity="warning", active=True, already_announced=True,
        )

    async def _handle_stop(self, observation: BrainInput) -> bool:
        text = str(observation.text.value or "").strip() if observation.text else ""
        if not is_stop(observation):
            return False
        self.observability.emit(
            "stop_intent",
            scope="interaction",
            session_id=observation.session_id,
            data={"input_id": observation.input_id, "text": text},
        )
        self.dispatch.interrupt("user_stop")
        if self._on_interrupt is not None:
            value = self._on_interrupt("user_stop")
            if hasattr(value, "__await__"):
                await value  # type: ignore[misc]
        # Deterministic fast path: run the stop tool and a fixed spoken ack in
        # one batch, no LLM round trip. The stop tool cancels all unfinished
        # tasks through the board (the scheduler then cancels the active task brain). The
        # batch runs as a real interaction turn so the input and its stop()
        # call replay into the model context and the monitor like any turn.
        # A system-origin stop (device fault) carries its own ack wording.
        ack_text = (
            str(observation.metadata.get("stop_ack_text") or "").strip()
            or STOP_ACK_TEXT
        )
        turn = self.observability.begin_turn(
            scope="interaction",
            session_id=observation.session_id,
            source="user",
            trigger=observation.trigger,
            reason="stop_fast_path",
            source_timestamp_ms=observation.timestamp_ms,
            input_data={
                "input_id": observation.input_id,
                "text": text,
                "fast_path": "stop",
                "anomaly_reason": str(observation.metadata.get("anomaly_reason") or ""),
            },
        )
        try:
            self.dispatch.last_spoken_reason = "stop_fast_path"
            outcome = await self.control.handle_output(
                BrainOutput(
                    text="",
                    tool_calls=(
                        ToolCall.create("stop", {}),
                        ToolCall.create("speak", {"text": ack_text}),
                    ),
                ),
                InvocationContext(
                    scope="interaction",
                    session_id=observation.session_id,
                    turn_id=turn.id,
                    input_text=text,
                ),
            )
        except Exception as exc:
            self.observability.finish_turn(turn, status="failed", error=exc)
            raise
        self.observability.finish_turn(turn, outcomes=(outcome,))
        if (len(text) >= 6 and observation.trigger in _USER_TRIGGERS
                and not observation.metadata.get("system_origin")
                and not observation.metadata.get("anomaly_fast_path")):
            # Keep the whole utterance for deferred review after the fast stop;
            # the tool history identifies which requests were already handled.
            self._defer_input(observation, "stop_fast_path")
        if observation.metadata.get("anomaly_reason") == "nav_stuck":
            # Stop cancels the active Task. Give Interaction an immediate
            # follow-up turn to inspect the latest frame and decide whether
            # to create a fresh navigation Task or ask a person for help.
            self._request_review("nav_stuck_review")
        anomaly = bool(observation.metadata.get("anomaly_fast_path"))
        anomaly_reason = str(
            observation.metadata.get("anomaly_reason") or "user_stop"
        ).strip()
        await self._report_state_change(
            key="motion" if anomaly else "runtime",
            status="stopped",
            reason=anomaly_reason,
            message=(
                f"设备异常已安全停止：{anomaly_reason}"
                if anomaly
                else "用户要求停止，当前任务已停止"
            ),
            severity="critical" if anomaly else "info",
            active=True,
            already_announced=True,
        )
        return True

    async def _report_state_change(self, **payload: Any) -> None:
        if self._on_state_change is None:
            if payload.get("key") == "asr" and payload.get("already_announced"):
                return
            # Lightweight/unit-test wiring without AgentRuntime still gets a
            # real state-review turn, although it has no shared state board.
            self.offer_state_review(
                str(payload.get("key") or "runtime"),
                str(payload.get("status") or "changed"),
                front=str(payload.get("severity") or "") == "critical",
            )
            return
        value = self._on_state_change(**payload)
        if hasattr(value, "__await__"):
            await value  # type: ignore[misc]

    def _offer(
        self,
        source: BrainInput | None,
        reason: str,
        *,
        user: bool = False,
        front: bool = False,
    ) -> None:
        events = _person_events(source)
        if events:
            remaining = [event for event in events if event["id"] not in self._person_event_done
                         or source.metadata.get("person_recheck")]
            remaining = [event for event in remaining if event["id"] not in self._person_event_inflight]
            if not remaining:
                self._emit_queue_drop(source, "duplicate_person_event", reason, "env", len(self.dispatch.environment))
                return
            source = replace(source, metadata={**source.metadata, "person_events": remaining})
        # Semantic visual/person events may replace an ambient pixel turn;
        # existing speech and protected/user turns keep the floor.
        if (events or _is_event_visual_reason(reason)) and not self._speaking_now():
            self._cancel_ordinary_visual()
        if not user and (
            review_data(source) or reason == "review"
            or reason.startswith(("task_review:", "task_execution:", "mission_review", "state_review:"))
            or reason in {"recall_review", "tool_results_ready", "nav_stuck_review"}
        ):
            self._cancel_ordinary_visual()
        self.dispatch.offer(source, reason, user=user, front=front,
                            stale=self._ordinary_visual_is_stale(source, reason),
                            busy=self._ordinary_visual_busy())

    def _emit_queue_drop(
        self,
        source: BrainInput | None,
        reason: str,
        dropped: str,
        lane: str,
        queue_size: int,
    ) -> None:
        self.observability.emit(
            "interaction_queue_coalesced",
            scope="interaction",
            session_id=self._session_id(source),
            data={
                "reason": reason,
                "dropped": dropped,
                "lane": lane,
                "queue_size": queue_size,
            },
        )

    def snapshot(self) -> dict[str, object]:
        review_focus = self.task_board.review_focus()
        return {
            "running": bool(self._workers) and not self._closing,
            # The slot is held until the fast loop settles completion and resets
            # Runtime's heartbeat, even if its decision task just finished.
            "decision_active": self.dispatch.active is not None,
            "decision_scheduling_type": self.dispatch.scheduling_type,
            "ordinary_visual_active": self.dispatch.active is not None
                and _is_ordinary_visual_reason(self.dispatch.dispatched_reason or self.dispatch.reason),
            "ordinary_visual_output_active": self._ordinary_visual_output_active(),
            "queued_non_visual_turns": len(self.dispatch.users) + sum(
                not _is_ordinary_visual_reason(reason) for _, reason in self.dispatch.environment
            ),
            "queued_turns": len(self.dispatch.users) + len(self.dispatch.environment),
            "queued_reminder_turns": len(self.dispatch.reminders),
            "queued_user_turns": len(self.dispatch.users),
            "agent_speaking": self._speaking_now(),
            "deferred_user_inputs": tuple(
                {
                    "input_id": item.input_id,
                    "text": item.text,
                    "reason": item.reason,
                    "ts": item.ts,
                }
                for item in self._deferred.snapshot()
            ),
            "proactive_enabled": self.dispatch.proactive_enabled,
            "task_review_focus_id": review_focus.id if review_focus is not None else "",
            "task_review_focus_state": (
                review_focus.state if review_focus is not None else ""
            ),
            "review_floor_held": self._report_floor_held() or self.dispatch.reminder_output_protected,
            "input_routing_active": self.dispatch.input_routing,
            **(self._review_scheduler.snapshot() if self._review_scheduler else {}),
        }

    def _session_id(self, source: BrainInput | None) -> str:
        if source is not None:
            return str(source.session_id or self._default_session_id)
        return self._default_session_id


def _scheduling_of(source: BrainInput | None) -> str:
    """User inputs hold the decision slot at their annotated rank; every other
    wake (frames, task/plan/review loops) is env-level unprotected."""

    if review_data(source):
        return "unprotected"

    if source is not None and source.trigger in _USER_TRIGGERS:
        value = str(source.metadata.get("scheduling_type") or "").strip()
        if value in {"unprotected", "protected", "priority_speech"}:
            return value
        return "protected"
    return "unprotected"


def _input_text(source: BrainInput | None) -> str:
    return (
        str(source.text.value or "").strip()
        if source is not None and source.text is not None
        else ""
    )


def _speaks(output: BrainOutput) -> bool:
    """Whether an output will be audible. Speech is the speak call alone:
    bare text is never spoken for any trigger kind."""

    return any(call.name == "speak" for call in output.tool_calls)


def _busy_text(
    running: Task | None,
    source: BrainInput | None,
    reason: str,
    spoken_text: str,
    speaking: bool = False,
    speaking_origin: str = "",
) -> str:
    """One compact sentence telling the gate what an interrupt would cut:
    the running task with its progress, plus what the active turn is
    handling (and broadcasting, if audio is actually in flight — a spoken
    line from an earlier turn only counts while the playback flag says so).
    The broadcast is labelled with the brain that produced it, so submit can
    weigh cutting a task report against cutting a dialogue answer."""

    parts: list[str] = []
    if running is not None:
        progress = f"（进展：{running.message}）" if running.message else ""
        parts.append(f"执行任务：{running.content}{progress}")
    source_text = _input_text(source)
    if source_text:
        speech = f"（{_speaking_label(speaking_origin, spoken_text)}）" if speaking and spoken_text else ""
        parts.append(f"正在处理：{source_text}{speech}")
    elif speaking:
        parts.append(_speaking_label(speaking_origin, spoken_text))
    elif reason:
        parts.append(f"正在处理：{_reason_label(reason)}")
    return "；".join(parts)


def _speaking_label(origin: str, spoken_text: str) -> str:
    origin_label = {
        "task": "任务播报",
        "interaction": "对话播报",
    }.get(str(origin or ""), "")
    prefix = f"正在播报（{origin_label}）" if origin_label else "正在播报"
    return f"{prefix}：{spoken_text}" if spoken_text else f"{prefix}语音"


def _frame_faces(observation: BrainInput) -> list[dict[str, Any]] | None:
    image = observation.image
    value = getattr(image, "value", None) if image is not None else None
    if not isinstance(value, dict):
        return None
    faces = value.get("faces")
    if not isinstance(faces, list):
        return None
    return [face for face in faces if isinstance(face, dict)]


def _exchange_line(user_text: str, spoken_text: str) -> str:
    return f"最近交互：用户“{_clip(user_text)}” → 机器人“{_clip(spoken_text)}”"


def _clip(text: str, limit: int = 20) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[:limit] + "…"


def _is_background(observation: BrainInput) -> bool:
    metadata = observation.metadata
    return bool(
        metadata.get("background_speech")
        or metadata.get("directed") is False
        or metadata.get("decision_eligible") is False
    )


def _drop_conflicting_silent(output: BrainOutput) -> BrainOutput:
    """silent never coexists with speak: drop it when a speak call is present.
    Bare text is inert (never spoken, never recorded), so it does not
    conflict with silence.
    """

    calls = output.tool_calls
    if not any(call.name == "silent" for call in calls):
        return output
    if not any(call.name == "speak" for call in calls):
        return output
    return BrainOutput(
        text=output.text,
        tool_calls=tuple(call for call in calls if call.name != "silent"),
    )


def _is_decision_frame(observation: BrainInput) -> bool:
    return observation.metadata.get("decision_eligible") is not False


# Human-readable cause for each gate-free routing path, written into the
# gate log so pass-through decisions are as auditable as model judgments.
_DIRECT_PATH_REASONS = {
    "wake_name": "命中唤醒关键词",
    "priority_speech": "按键/唤醒词直通",
    "idle_direct": "空闲提交",
}
