# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from typing import Any, Callable

from main_agent.contracts import BrainInput
from main_agent.tools import InvocationContext
from utils.serialization import to_jsonable

from main_agent.runtime.execution.control import RuntimeControl
from main_agent.runtime.execution.audio import RuntimeAudioControl
from main_agent.runtime.observability import RuntimeObservability
from main_agent.runtime.content.perception.observations import ObservationHub
from main_agent.runtime.content.work.plans import PlanBoard
from main_agent.runtime.scheduling.review import RuntimeReviewScheduler
from main_agent.runtime.scheduling.task import TaskScheduler
from main_agent.runtime.content.state import RuntimeState
from main_agent.runtime.execution.speech import RuntimeOutputState, RuntimeSpeechState
from main_agent.runtime.content.work.task_frames import TaskFrameBoard
from main_agent.runtime.content.work.task_inputs import TaskInbox
from main_agent.runtime.content.work.tasks import TaskBoard
from main_agent.runtime.content.memory.timeline import RuntimeEvent, RuntimeTimeline
from main_agent.runtime.content.views.provider import RuntimeViewProvider
from main_agent.runtime.input.pipeline import RuntimeInputPipeline
from main_agent.runtime.access import RuntimeAccess
from main_agent.runtime.recording import RuntimeRecording, now_ms, snapshot_of
from main_agent.runtime.content.perception.media import AudioWindow
from main_agent.runtime.scheduling.events import EventRouter
from main_agent.runtime.scheduling.dispatch import InteractionDispatch
from main_agent.runtime.scheduling.timers import RuntimeTimers
from main_agent.runtime.owners import OwnerSubscriptions
from main_agent.runtime.subscriptions import RuntimeSubscriptions
from main_agent.runtime.content.store import ContentStore
from main_agent.runtime.context import RuntimeContext
from main_agent.runtime.content.catalog import CONTENT_DESCRIPTIONS, CONTENT_OPTIONS

logger = logging.getLogger(__name__)


class AgentRuntime(RuntimeAccess, RuntimeInputPipeline, RuntimeRecording, RuntimeTimers, RuntimeAudioControl):
    """Shared facts, routing and execution boundary for brain capabilities.

    Runtime owns ordering, state, scheduling and routing. Prompt construction,
    semantic decisions, tool implementations and memory cognition stay out.
    """

    def __init__(
        self,
        task_board: TaskBoard,
        observations: ObservationHub,
        interaction: Any,
        task_runner: Any,
        control: RuntimeControl,
        memory: Any,
        *,
        dispatch: InteractionDispatch,
        events: EventRouter,
        output: Any | None = None,
        output_state: RuntimeOutputState | None = None,
        speech: RuntimeSpeechState | None = None,
        task_inputs: TaskInbox | None = None,
        task_frames: TaskFrameBoard | None = None,
        mission_store: Any | None = None,
        reminder_store: Any | None = None,
        plan_board: PlanBoard | None = None,
        deferred: Any | None = None,
        observability: RuntimeObservability | None = None,
        timeline: RuntimeTimeline | None = None,
        state: RuntimeState | None = None,
        views: RuntimeViewProvider | None = None,
        visual_brain: Any | None = None,
        on_speaker_turn_interrupted: Callable[[str], Awaitable[Any] | Any] | None = None,
        housekeeping_interval_sec: float | None = None,
        visual_frame_timeout_sec: float = 10.0,
        heartbeat_sec: float = 60.0,
        task_review_interval_sec: float = 10.0,
        active_mission_review_interval_sec: float = 30.0,
        review_visual_frames: int = 3,
        review_visual_max_age_ms: int = 3000,
        bind_existing_owners: bool = True,
        interrupt_on_speech_start: bool = False,
        todo_review_interval_sec: float = 60.0,
    ) -> None:
        self.events = events
        self.dispatch = dispatch
        self.dispatch.cancel_execution = control.cancel
        self.task_board = task_board
        self.observations = observations
        self.interaction = interaction
        self.task_runner = task_runner
        self.control = control
        self.memory = memory
        self.task_inputs = task_inputs
        self.task_frames = task_frames
        self.missions = mission_store
        self.reminders = reminder_store
        self.plans = plan_board
        self.deferred = deferred
        self.observability = observability or RuntimeObservability()
        self.timeline = timeline or RuntimeTimeline()
        self.state = state or RuntimeState()
        self.visual_brain = visual_brain
        self.todo_brain = None
        self._todo_review_interval_sec = max(0.1, float(todo_review_interval_sec))
        self._interrupt_on_speech_start = bool(interrupt_on_speech_start)
        self._visual_disabled_samples = 0
        self.output = output
        self.output_state = output_state or RuntimeOutputState(self.state)
        if views is None:
            from main_agent.prompts import get_agent_prompt
            content = ContentStore(task_board, observations, self.timeline, self.state,
                plans=plan_board, missions=mission_store, reminders=reminder_store,
                inputs=task_inputs, frames=task_frames, deferred=deferred,
                tools=control.history, agent=get_agent_prompt())
            views = RuntimeContext(RuntimeViewProvider(content), memory)
        self.views = views
        self.content = views.content
        self.audio = self.content.perception.audio
        self.views.set_history_summary_requester(self.request_history_summary)
        self.scheduler = TaskScheduler(task_board, task_runner, control)
        self.speech = speech or RuntimeSpeechState(self.state, owner=lambda: self.dispatch.turn_id,
                                                  changed=self.record_speech_state)
        self.dispatch.output_origin = lambda: self.speech.origin
        self.control.set_result_transform(self._finalize_tool_result)
        self._review_visual_frames = max(1, int(review_visual_frames))
        self._review_visual_max_age_ms = max(0, int(review_visual_max_age_ms))
        self.reviews = RuntimeReviewScheduler(
            offer=self._offer_review,
            busy=self._review_busy,
            enabled=lambda: bool(self.dispatch.proactive_enabled)
                or self.task_board.review_focus() is not None,
            checks=self._review_checks,
            frame_refs=self._review_frame_refs,
            valid_cause=self._review_cause_valid,
            heartbeat_sec=heartbeat_sec,
            task_review_interval_sec=task_review_interval_sec,
            active_mission_review_interval_sec=active_mission_review_interval_sec,
            cadence=self._review_cadence,
            session_id=self.dispatch.session_id,
            execution_by_call=True,
            pending_sources=lambda: tuple(source for source, _ in self.dispatch.environment if source is not None),
            event_details=self._review_event_details,
        )
        self.interaction.set_review_scheduler(self.reviews)
        if housekeeping_interval_sec is None:
            housekeeping_interval_sec = max(
                5.0, self.task_board.terminal_retention_ms / 4000.0
            )
        self._housekeeping_interval = float(housekeeping_interval_sec)
        self._visual_frame_timeout = max(1.0, float(visual_frame_timeout_sec))
        self._visual_watch_started_at = time.monotonic()
        self._last_visual_frame_at: float | None = None
        self._on_speaker_turn_interrupted = on_speaker_turn_interrupted
        self._workers: list[asyncio.Task[None]] = []
        self._closed = False
        self._running = False
        self._speech_memory_refs: dict[str, tuple[int, list[str]]] = {}
        self._speech_memory_frames: dict[str, tuple[BrainInput, ...]] = {}
        self._last_task_states = {task.id: task.state for task in task_board.snapshot()}
        self._last_task_signatures = {task.id: (task.state, task.pause_reason) for task in task_board.snapshot()}
        self._task_event_deliveries: set[asyncio.Task] = set()
        self._last_execution_phases = {}
        self._memory_content_commits: set[tuple[str, int]] = set()
        self.contents = self.views.contents
        self.task_board.delivery_pending = self.state.deliveries.unfinished
        self.interaction.output_deliveries = self.state.deliveries
        for name in self.content_sources():
            self.contents.describe(name, description=CONTENT_DESCRIPTIONS.get(name, name),
                schema={"description": f"Canonical {name} content; existing owner value and media references"},
                options_schema={"type": "object", "properties": CONTENT_OPTIONS.get(name, {}), "additionalProperties": False})
        self.subscriptions = RuntimeSubscriptions(self)
        self.views.subscriptions = self.subscriptions
        if self.visual_brain is not None:
            self.visual_brain.event_allowed = lambda name, event: self.subscriptions.event_allowed(
                InvocationContext(scope="visual", session_id=event.session_id), name, event)
        self.interaction.event_allowed = lambda name, event: self.subscriptions.event_allowed(
            InvocationContext(scope="interaction", session_id=self.dispatch.session_id), name, event)
        self.interaction.reminder_event_routed = self._reminder_event_routed
        self.task_runner.event_allowed = lambda name, event: self.subscriptions.event_allowed(
            InvocationContext(scope="task", session_id=event.session_id, task_id=event.ref), name, event)
        if self.task_inputs is not None:
            self.task_inputs.set_change_sink(self._task_input_changed)
        self._unsubscribe_state = self.state.subscribe(self._publish_state)
        self._unsubscribe_tasks = task_board.subscribe(self._record_task)
        self._unsubscribe_execution = task_board.subscribe_execution(self._record_execution)
        self._unsubscribe_plans = (
            plan_board.subscribe(self._record_plan)
            if plan_board is not None
            else lambda: None
        )
        self._unsubscribe_missions = (
            mission_store.subscribe(self._record_mission)
            if mission_store is not None and callable(getattr(mission_store, "subscribe", None))
            else lambda: None
        )
        self._unsubscribe_reminders = (
            reminder_store.subscribe(self._record_reminder)
            if reminder_store is not None else lambda: None
        )
        self.control.set_event_sink(self.record_control_event)
        self.observability.set_state_provider(self._observable_state)
        set_summary_sink = getattr(memory, "set_summary_sink", None)
        if callable(set_summary_sink):
            set_summary_sink(self.commit_summary)
        set_reconcile_sink = getattr(memory, "set_reconcile_sink", None)
        if callable(set_reconcile_sink):
            set_reconcile_sink(self.reconcile_summaries)
        set_discard_sink = getattr(memory, "set_discard_sink", None)
        if callable(set_discard_sink):
            set_discard_sink(self.discard_segment)
        set_persisting_sink = getattr(memory, "set_persisting_sink", None)
        if callable(set_persisting_sink):
            set_persisting_sink(self.defer_summary_segment)
        set_memory_event_sink = getattr(memory, "set_event_sink", None)
        if callable(set_memory_event_sink):
            set_memory_event_sink(self.record_memory_event)
        set_memory_result_ack = getattr(interaction, "set_memory_result_ack", None)
        if callable(set_memory_result_ack):
            set_memory_result_ack(getattr(memory, "acknowledge_memory_result", None))
        self.owner_subscriptions = OwnerSubscriptions(self) if bind_existing_owners else None

    async def run(self) -> None:
        self._running = True
        self.observability.emit("runtime_started", data=self._observable_state())
        visible_tools = getattr(self.task_runner, "visible_tool_names", None)
        self.observability.emit(
            "registry_tools_visible",
            scope="task",
            data={
                "brain": "task",
                "tools": list(visible_tools()) if callable(visible_tools) else [],
            },
        )
        start_memory = getattr(self.memory, "start", None)
        if callable(start_memory):
            start_memory()
        self._workers = [
            asyncio.create_task(self.interaction.run(), name="interaction-brain"),
            asyncio.create_task(self.dispatch.run(
                self.interaction.run_turn, prepare=self.interaction.prepare_turn,
                reminder=lambda occurrence: self.interaction.prepare_reminder(occurrence) if self._reminder_enabled(occurrence) else None,
            ), name="interaction-dispatch"),
            asyncio.create_task(self.reviews.run(), name="runtime-review-heartbeat"),
            asyncio.create_task(self.scheduler.run(), name="task-scheduler"),
            asyncio.create_task(self._housekeeping_loop(), name="runtime-housekeeping"),
            asyncio.create_task(self._stall_watch_loop(), name="runtime-stall-watch"),
            asyncio.create_task(self._visual_watchdog_loop(), name="runtime-visual-watchdog"),
            *([asyncio.create_task(self.todo_brain.run(), name="todo-brain"),
               asyncio.create_task(self._todo_loop(), name="runtime-todo-inspection")]
              if self.todo_brain is not None else []),
            *([asyncio.create_task(self._reminder_loop(), name="runtime-reminders")] if self.reminders is not None else []),
        ]
        try:
            await asyncio.gather(*self._workers)
        except asyncio.CancelledError:
            if not self._closed:
                raise
        finally:
            self._running = False
            await self.close()

    def set_agent_speaking(self, speaking: bool, *, text: str = "", speech_id: str = "") -> None:
        if self.speech.managed:
            # Browser receipts describe audio pieces, not whole replies.
            return
        self.speech.note_playback(speaking, text=text, speech_id=speech_id)
        self.record_speech_state()

    def record_speech_state(self) -> None:
        snapshot = self.state.snapshot()
        turn_id, speech_id = self.speech.delivery_reference
        changed = self.state.deliveries.note_output(
            turn_id=turn_id, speech_id=speech_id,
            status=snapshot.agent_output_status, text=snapshot.current_agent_text)
        if not self._closed:
            for task_id in changed:
                task = self.task_board.get(task_id)
                if task is not None and task.state not in {"completed", "failed", "cancelled"}:
                    self.reviews.request(f"task_review:{task_id}:delivery")
        self.observability.emit(
            "output_changed",
            data={"agent_speaking": snapshot.agent_speaking, "text": snapshot.current_agent_text or snapshot.last_agent_text,
                  "status": snapshot.agent_output_status},
        )
        if not self._closed:
            if changed:
                self.content_changed("state", session_id=self.dispatch.session_id, persisted=False)

    def set_output_muted(self, muted: bool) -> None:
        self.state.set_output_muted(muted)

    def record_output_event(self, kind: str, payload: dict[str, Any]) -> None:
        if not self._closed:
            self.speech.note_event(kind, payload)
        if kind in {"discarded", "suppressed_muted"} and payload.get("turn_id"):
            self.state.deliveries.abandon_pending(str(payload["turn_id"]))
        if kind == "interrupted":
            note = getattr(self.interaction, "note_output_interrupted", None)
            if callable(note):
                note()
        self.observability.emit(
            f"output_{str(kind or 'event')}",
            data=dict(payload),
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._running = False
        for delivery in tuple(self._task_event_deliveries):
            delivery.cancel()
        await asyncio.gather(*self._task_event_deliveries, return_exceptions=True)
        if self.todo_brain is not None:
            await self.todo_brain.close()
        if self.visual_brain is not None:
            await self.visual_brain.close()
        interrupt = getattr(self.output, "interrupt", None)
        if callable(interrupt):
            result = interrupt("runtime_closed")
            if hasattr(result, "__await__"):
                await result
        await self.dispatch.close()
        self.subscriptions.close()
        self.events.close()
        if self.owner_subscriptions is not None:
            self.owner_subscriptions.close()
        if self.task_inputs is not None:
            self.task_inputs.set_change_sink(None)
        self.audio.clear()
        self.reviews.close()
        self.speech.close()
        self._unsubscribe_state()
        self._unsubscribe_tasks()
        self._unsubscribe_execution()
        self._unsubscribe_plans()
        self._unsubscribe_missions()
        self._unsubscribe_reminders()
        await self.views.close()
        self.contents.close()
        while (segment := self.timeline.seal()) is not None:
            self._submit_segment(segment)
        await asyncio.gather(
            self.interaction.close(),
            self.scheduler.close(),
            self.task_runner.close(),
            return_exceptions=True,
        )
        for worker in self._workers:
            worker.cancel()
        for worker in self._workers:
            with suppress(asyncio.CancelledError):
                await worker
        self._workers.clear()
        flush_board = getattr(self.task_board, "flush", None)
        if callable(flush_board):
            await flush_board()
        close_memory = getattr(self.memory, "close", None)
        if callable(close_memory):
            await close_memory()
        self.observability.emit("runtime_stopped", data=self._observable_state())

    async def flush(self) -> None:
        """Seal and persist all durable evidence without closing Runtime."""

        while (segment := self.timeline.seal()) is not None:
            self._submit_segment(segment)
        drain = getattr(self.memory, "drain", None)
        if callable(drain):
            await drain()

    def mission_snapshot(self) -> Any:
        snapshot = getattr(self.missions, "snapshot", None)
        return snapshot() if callable(snapshot) else None


    def snapshot(self) -> dict[str, Any]:
        value = self._observable_state()
        value["observability"] = self.observability.snapshot()
        return value

    def _observable_state(self) -> dict[str, Any]:
        mission = self.mission_snapshot()
        reminders = self.reminders.board(self.dispatch.session_id) if self.reminders is not None else None
        memory_health = getattr(self.memory, "health_snapshot", None)
        return {
            "lifecycle": {"running": self._running, "closed": self._closed},
            "speech": to_jsonable(self.state.snapshot()),
            "missions": (
                mission.model_dump(mode="json")
                if mission is not None and callable(getattr(mission, "model_dump", None))
                else None
            ),
            "reminders": reminders.model_dump(mode="json") if reminders is not None else None,
            "progress": {task.id: to_jsonable(self.task_board.execution(task.id))
                         for task in self.task_board.snapshot() if self.task_board.execution(task.id) is not None},
            "tasks": {
                "revision": self.task_board.revision,
                "items": [
                    {
                        **task.model_dump(mode="json"),
                        "elapsed_ms": self.task_board.elapsed_ms(task.id),
                    }
                    for task in self.task_board.snapshot()
                ],
                "running_id": (
                    self.task_board.current_running().id
                    if self.task_board.current_running() is not None
                    else ""
                ),
            },
            "plans": (
                {
                    "revision": self.plans.revision,
                    "items": [
                        plan.model_dump(mode="json") for plan in self.plans.snapshot()
                    ],
                }
                if self.plans is not None
                else None
            ),
            "brains": {
                "interaction": snapshot_of(self.interaction),
                "task": snapshot_of(self.task_runner),
                "visual": (snapshot_of(self.visual_brain) if self.visual_brain is not None
                           else {"enabled": False, "status": "disabled",
                                 "counts": {"skipped_disabled": self._visual_disabled_samples}}),
            },
            "observations": snapshot_of(self.observations),
            "task_inputs": snapshot_of(self.task_inputs),
            "scheduler": snapshot_of(self.scheduler),
            "dispatch": self.dispatch.snapshot(),
            "events": self.events.snapshot(),
            "content_sources": self.content_sources(),
            "control": snapshot_of(self.control),
            "memory": memory_health() if callable(memory_health) else {},
            "timeline": {
                "event_count": len(self.timeline.snapshot()),
                "active_event_count": len(self.timeline.active_snapshot()),
                "summary_count": len(self.timeline.summaries()),
            },
        }
