# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace, field
from typing import Any

from main_agent.contracts import BrainInput, VisualFrameInput
from main_agent.tools import ToolCall, ToolResult, InvocationContext
from main_agent.runtime.content.agent.settings import AGENT_PARTS, DEFAULT_AGENT_PARTS

from main_agent.runtime.content.work.contracts import Task
from main_agent.runtime.content.perception.observations import ObservationHub
from main_agent.runtime.content.work.plans import Plan, PlanBoard
from main_agent.runtime.content.state import RuntimeState, RuntimeStateSnapshot
from main_agent.runtime.content.work.task_frames import TaskFrameBoard, TaskFrameSnapshot
from main_agent.runtime.content.work.task_inputs import TaskInbox, TaskSupplement
from main_agent.runtime.content.work.tasks import TaskBoard
from main_agent.runtime.content.work.task_notes import TaskNote
from main_agent.runtime.content.memory.timeline import RuntimeEvent, RuntimeSummary, RuntimeTimeline


@dataclass(frozen=True)
class InteractionRuntimeView:
    tasks: tuple[Task, ...]
    plans: tuple[Plan, ...]
    inputs: tuple[BrainInput, ...]
    frames: tuple[BrainInput, ...]
    events: tuple[RuntimeEvent, ...]
    summaries: tuple[RuntimeSummary, ...]
    tool_results: tuple[tuple[ToolCall, ToolResult], ...]
    memory: Any
    state: RuntimeStateSnapshot
    task_elapsed_ms: dict[str, int]
    missions: Any = None
    reminders: Any = None
    deferred: Any = ()
    frame_events: tuple[RuntimeEvent, ...] = ()
    task_created_ms: dict[str, int] | None = None
    task_finished_ms: dict[str, int] | None = None
    executions: dict[str, tuple[str, str, str]] | None = None
    task_tools: dict[str, tuple[tuple[ToolCall, ToolResult], ...]] | None = None
    recent_completed: tuple[Task, ...] = ()
    recent_failed: tuple[Task, ...] = ()
    navigation_ranges: tuple[dict[str, Any], ...] = ()
    person_presence: dict[str, Any] | None = None
    deliveries: tuple[dict[str, str], ...] = ()
    subscribed_content: dict[str, Any] = field(default_factory=dict)
    task_notes: dict[str, tuple[TaskNote, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskRuntimeView:
    task: Task
    plan: Plan | None
    supplements: tuple[TaskSupplement, ...]
    frames: tuple[BrainInput, ...]
    start_snapshot: TaskFrameSnapshot | None = None
    summaries: tuple[RuntimeSummary, ...] = ()
    tool_results: tuple[tuple[ToolCall, ToolResult], ...] = ()
    memory: Any = None
    state: RuntimeStateSnapshot | None = None
    session_id: str = "default"
    execution_text: str = ""
    execution_phase: str = ""
    subscribed_content: dict[str, Any] = field(default_factory=dict)
    notes: tuple[TaskNote, ...] = ()


class RuntimeViewProvider:
    """Provide immutable source data; Brain context builders own rendering."""

    def __init__(self, content) -> None:
        self.content = content
        self.contents = content.registry
        self.subscriptions = None
        self.agent_settings = content.agent

    async def read(self, source: str, query: dict[str, Any] | None = None) -> Any:
        """Internal brain view entry, separate from Runtime's public area registry."""
        query = dict(query or {})
        if source == "interaction":
            return await self.interaction(query=query, memory=query.pop("memory_prefetch", None))
        if source == "task":
            task_id = str(query.get("task_id") or "")
            task = self.content.work.tasks.get(task_id)
            if task is None or task.session_id != str(query.get("session_id") or "default"):
                raise KeyError("Unknown task in this session")
            return await self.task(task_id, query=query, include_memory=bool(query.pop("include_memory", True)))
        return await self.read_component(source, query)

    async def read_component(self, name, query=None):
        return await self.content.read_component(name, query)

    def selected_content(self, scope, name=None, *, session_id="default", task_id=""):
        if self.subscriptions is None:
            return {}
        context = InvocationContext(scope=scope, session_id=session_id, task_id=task_id)
        return self.subscriptions.rules(context) if name is None else self.subscriptions.component_options(context, name)

    def agent_prompt(self, scope, *, session_id="default", task_id="") -> str:
        # Static settings bypass live view collection and tool-result replay.
        options = (self.selected_content(scope, "agent", session_id=session_id, task_id=task_id)
                   if self.subscriptions is not None else {"include": DEFAULT_AGENT_PARTS.get(scope, ())})
        return self.agent_settings.render(tuple(options.get("include", AGENT_PARTS))) if options is not None else ""

    def configure_history(self, **options: Any) -> None:
        self.content.perception.observations.configure_retained_visuals(**options)

    def prune_history(self, session_id: str, frame_refs, cutoff_ms: int,
                      retained_events: tuple[RuntimeEvent, ...] = ()) -> None:
        self.content.perception.observations.prune_summarized_visuals(session_id, frame_refs)
        self.content.perception.observations.prune_retained_visuals(session_id, cutoff_ms)
        self.content.memory.timeline.prune_summary_coverage(session_id, retained_events)

    async def interaction(
        self,
        *,
        query: dict[str, Any],
        memory: Any | None = None,
    ) -> InteractionRuntimeView:
        # Session-literal reads: perception normalizes every brain input to
        # "default", so promoting a default query to the sole capture session
        # would only re-split the timeline if a second session ever leaked in.
        session_id = str(query.get("session_id") or "default")
        query = {**query, "session_id": session_id}
        context = InvocationContext(scope="interaction", session_id=session_id)
        subscriptions = self.subscriptions
        custom = {}
        if subscriptions:
            query = {**query, **(subscriptions.component_options(context, "memory") or {}), "session_id": session_id}
            if subscriptions.component_options(context, "memory") is None:
                memory = {}
        state = self.content.state.snapshot()
        visual_available = getattr(state, "visual_available", None) is not False
        visual_window = (
            _session_visuals(
                self.content.perception.observations.visual_window(),
                session_id=session_id,
            )
            if visual_available
            else ()
        )
        frame_events = self._interaction_frame_events(session_id) if visual_available else ()
        memory_query = _with_visuals(
            query, visual_window,
            identity_frames=tuple(event.data.get("frame") for event in frame_events),
        )
        if memory is None:
            memory = await self.read_component("long_term", memory_query)
        elif inspect.isawaitable(memory):
            # Gate-time prefetch: the retrieval already ran while the gate was
            # judging; awaiting here only bridges the remaining time.
            memory = await memory
        # Memory may have awaited network/storage while state and media changed.
        custom = await subscriptions.load_custom(context) if subscriptions else {}
        # Assemble the live portion without another await; retrieval retains its
        # own evidence references instead of freezing the whole runtime view.
        state = self.content.state.snapshot()
        visual_available = getattr(state, "visual_available", None) is not False
        visual_window = _session_visuals(self.content.perception.observations.visual_window(), session_id=session_id) if visual_available else ()
        frame_events = self._interaction_frame_events(session_id) if visual_available else ()
        view = InteractionRuntimeView(
            task_notes={task.id: self.content.work.tasks.notes_for(task.id) for task in self.content.work.tasks.snapshot()
                        if task.session_id == session_id and self.content.work.tasks.notes_for(task.id)},
            deliveries=self.content.state.deliveries.snapshot(session_id=session_id),
            person_presence=(self.content.perception.observations.person_presence(session_id)
                             if getattr(state, "visual_available", None) is not False
                             else {"available": False, "faces": []}),
            tasks=self.content.work.tasks.snapshot(),
            recent_completed=self.content.work.tasks.recent_completed(),
            recent_failed=self.content.work.tasks.recent_failed(),
            navigation_ranges=self.content.memory.timeline.navigation_snapshot(
                session_id=session_id, now_ms=int(query.get("now_ms") or 0)),
            plans=self.content.work.plans.snapshot() if self.content.work.plans is not None else (),
            inputs=tuple(
                item
                for item in self.content.perception.observations.recent_inputs()
                if str(item.session_id or "default") == session_id
            ),
            frames=visual_window,
            events=self.content.memory.timeline.snapshot(session_id=session_id),
            frame_events=frame_events,
            summaries=self.content.memory.timeline.summaries(session_id=session_id),
            tool_results=self.content.memory.tools.results_for("interaction", session_id=session_id),
            memory=memory,
            state=state,
            task_elapsed_ms={
                task.id: self.content.work.tasks.elapsed_ms(task.id)
                for task in self.content.work.tasks.snapshot()
            },
            task_created_ms={
                task.id: self.content.work.tasks.created_at_ms(task.id)
                for task in self.content.work.tasks.snapshot()
            },
            task_finished_ms={
                task.id: self.content.work.tasks.finished_at_ms(task.id)
                for task in self.content.work.tasks.snapshot()
            },
            executions=self._execution_pairs(),
            task_tools={
                task.id: self.content.memory.tools.results_for("task", task_id=task.id, session_id=session_id)
                for task in self.content.work.tasks.snapshot()
                if task.state in {"running", "paused"}
            },
            missions=self._store_snapshot(self.content.work.missions),
            reminders=self.content.work.reminders.board(session_id) if self.content.work.reminders is not None else None,
            deferred=(
                self.content.perception.deferred.snapshot()
                if self.content.perception.deferred is not None and callable(getattr(self.content.perception.deferred, "snapshot", None))
                else ()
            ),
        )
        return subscriptions.project(view, context, custom, self) if subscriptions else view

    def _interaction_frame_events(self, session_id: str) -> tuple[RuntimeEvent, ...]:
        retained = tuple(
            event
            for item in self.content.perception.observations.retained_visuals()
            for event in (frame_event(item),)
            if event is not None and event.session_id == session_id
        )
        if getattr(self.content.perception.observations, "retained_visual_policy", "rolling") == "epoch":
            return retained
        return retained or self.content.memory.timeline.recent_frames(session_id=session_id)

    async def interaction_memory(self, *, query: dict[str, Any]) -> Any:
        """Read the shared automatic snapshot, including confirmed summaries."""
        return await self._memory_view(self._interaction_memory_query(query))

    async def close(self) -> None:
        pass

    def _interaction_memory_query(self, query: dict[str, Any]) -> dict[str, Any]:
        session_id = str(query.get("session_id") or "default")
        query = {**query, "session_id": session_id, "identity_observations":
                 query.get("_memory_explicit_identities", query.get("identity_observations") or [])}
        visual_available = getattr(self.content.state.snapshot(), "visual_available", None) is not False
        visual_window = (
            _session_visuals(
                self.content.perception.observations.visual_window(),
                session_id=session_id,
            )
            if visual_available
            else ()
        )
        frame_events = self._interaction_frame_events(session_id) if visual_available else ()
        return _with_visuals(
            query, visual_window,
            identity_frames=tuple(event.data.get("frame") for event in frame_events),
        )

    def visual_batch(
        self,
        *,
        anchor_timestamp_ms: int,
        count: int,
        max_age_ms: int,
        session_id: str = "default",
        source_id: str = "",
    ) -> tuple[BrainInput, ...]:
        """Pull one immutable visual clip from Runtime's live frame buffer."""

        return self.content.perception.observations.visual_batch(
            anchor_timestamp_ms=anchor_timestamp_ms,
            count=count,
            max_age_ms=max_age_ms,
            session_id=session_id,
            source_id=source_id,
        )

    async def task(self, task_id: str, *, query: dict[str, Any], include_memory: bool = True) -> TaskRuntimeView:
        evidence = self._task_snapshot(task_id, query)
        context = InvocationContext(scope="task", session_id=evidence.session_id, task_id=task_id)
        subscriptions = self.subscriptions
        custom = {}
        memory_query = _with_visuals(
            {**query, "session_id": evidence.session_id}, evidence.frames,
            identity_frames=evidence.start_snapshot.frames if evidence.start_snapshot is not None else (),
        )
        memory_query["query"] = "\n".join(part for part in (
            evidence.task.content, *(item.text for item in evidence.supplements), str(query.get("query") or ""),
        ) if part)
        if subscriptions:
            memory_query = {**memory_query, **(subscriptions.component_options(context, "memory") or {}),
                            "session_id": evidence.session_id, "task_id": task_id}
        selected_memory = not subscriptions or subscriptions.component_options(context, "memory") is not None
        memory = await self.read_component("long_term", memory_query) if include_memory and selected_memory else None
        # Task, supplements, execution and media can change during the slow read.
        custom = await subscriptions.load_custom(context) if subscriptions else {}
        view = replace(self._task_snapshot(task_id, query), memory=memory)
        return subscriptions.project(view, context, custom, self) if subscriptions else view

    def _task_snapshot(self, task_id: str, query: dict[str, Any]) -> TaskRuntimeView:
        task = self.content.work.tasks.get(task_id)
        if task is None:
            raise KeyError(f"Unknown task: {task_id}")
        all_supplements = (
            self.content.work.inputs.snapshot(task_id)
            if self.content.work.inputs is not None
            else ()
        )
        task_session = str(task.session_id or "default")
        query_session = str(query.get("session_id") or "default")
        session_id = (
            task_session
            if task_session != "default" or query_session == "default"
            else query_session
        )
        if session_id == "default" and all_supplements:
            session_id = str(all_supplements[-1].session_id or "default")
        state = self.content.state.snapshot()
        all_visuals = self.content.perception.observations.visual_window() if state.visual_available is not False else ()
        if session_id == "default":
            non_default_sessions = {
                str(item.session_id or "default")
                for item in all_visuals
                if str(item.session_id or "default") != "default"
            }
            # A task-start wake has no source session yet. Adopting the only
            # visual session is safe; ambiguity yields no cross-session frame.
            if len(non_default_sessions) == 1:
                session_id = next(iter(non_default_sessions))
        supplements = tuple(
            item
            for item in all_supplements
            if str(item.session_id or "default") == session_id
        )
        start_snapshot = (
            self.content.work.frames.snapshot(task_id)
            if self.content.work.frames is not None
            else None
        )
        if (
            start_snapshot is not None
            and str(start_snapshot.session_id or "default") != session_id
        ):
            start_snapshot = None
        query = {**query, "session_id": session_id}
        visual_window = _session_visuals(
            all_visuals,
            session_id=session_id,
        )
        execution = self.content.work.tasks.execution(task_id)
        return TaskRuntimeView(
            task=task,
            notes=self.content.work.tasks.notes_for(task.id),
            plan=self.content.work.plans.get_for_task(task_id) if self.content.work.plans is not None else None,
            supplements=supplements,
            frames=visual_window,
            start_snapshot=start_snapshot,
            summaries=self.content.memory.timeline.summaries(limit=6, session_id=session_id),
            tool_results=self.content.memory.tools.results_for("task", task_id=task_id, session_id=task.session_id),
            state=state,
            session_id=session_id,
            execution_phase=execution.phase if execution is not None else "",
            execution_text=execution.text if execution is not None else "",
        )

    def _execution_pairs(self) -> dict[str, tuple[str, str, str]]:
        pairs: dict[str, tuple[str, str, str]] = {}
        for task in self.content.work.tasks.snapshot():
            snapshot = self.content.work.tasks.execution(task.id)
            if snapshot is not None and (snapshot.text or snapshot.tool):
                pairs[task.id] = (snapshot.phase, snapshot.text, snapshot.tool)
        return pairs

    async def _memory_view(self, query):
        return self.content.memory.long_term.read(query)

    @staticmethod
    def _store_snapshot(store: Any) -> Any:
        if store is None or not callable(getattr(store, "snapshot", None)):
            return None
        return store.snapshot()


def _with_visuals(
    query: dict[str, Any],
    observations: tuple[BrainInput, ...],
    *,
    identity_frames: tuple[Any, ...] = (),
) -> dict[str, Any]:
    value = dict(query)
    value["_memory_explicit_identities"] = query.get(
        "_memory_explicit_identities", query.get("identity_observations") or [])
    if "now_ms" not in value and value.get("timestamp_ms"):
        value["now_ms"] = int(value.get("timestamp_ms") or 0)
    trigger = value.get("trigger") if isinstance(value.get("trigger"), dict) else {}
    if not trigger.get("ts_ms") and value.get("now_ms"):
        value["trigger"] = {**trigger, "ts_ms": int(value["now_ms"])}
    frames: list[dict[str, Any]] = []
    # Memory retrieval only needs a compact current visual hint. The Runtime
    # buffer may be much larger so Interaction can assemble short clips.
    for observation in observations[-9:]:
        if observation.image is None or not isinstance(observation.image.value, dict):
            continue
        # image.value is the VisualFrameInput dump the perception plane
        # published (validated before it ever got here), so re-running
        # model_validate + model_dump would only copy the same nine-frame
        # payload again on every turn. Shared by reference: consumers of the
        # memory query must treat visual_frames as read-only.
        frames.append(observation.image.value)
    value["visual_frames"] = frames
    # Keep the retrieval hint recent, but resolve every historical/start-frame
    # identity that this consumer can display. These compact records carry no
    # extra image payload and never become the current visible-person list.
    identities = {
        (str(item.get("identity_store_id") or ""), str(item.get("person_id") or "")): dict(item)
        for item in query.get("identity_observations") or ()
        if isinstance(item, dict)
    }
    for frame in (*identity_frames, *frames):
        faces = frame.get("faces") if isinstance(frame, dict) else getattr(frame, "faces", None)
        for face in faces or ():
            get = face.get if isinstance(face, dict) else lambda key, default=None: getattr(face, key, default)
            store_id, person_id = str(get("identity_store_id") or ""), str(get("person_id") or "")
            if not store_id or not person_id or get("identity_status") != "confirmed":
                continue
            key = (store_id, person_id)
            revision = int(get("identity_revision") or 0)
            if key in identities and int(identities[key].get("identity_revision") or 0) >= revision:
                continue
            identities[key] = {
                "identity_store_id": store_id, "person_id": person_id,
                "identity_revision": revision,
            }
    if identities:
        value["identity_observations"] = list(identities.values())
    return value


def frame_event(observation: BrainInput) -> RuntimeEvent | None:
    if observation.image is None or not isinstance(observation.image.value, dict):
        return None
    try:
        frame = VisualFrameInput.model_validate(observation.image.value)
    except Exception:
        return None
    return RuntimeEvent(
        kind="frame",
        timestamp_ms=int(observation.timestamp_ms or 0),
        session_id=str(observation.session_id or "default"),
        ref=str(observation.image.id or observation.input_id),
        data={
            "metadata": dict(observation.metadata),
            "frame": frame,
        },
        id=f"retained_{observation.image.id or observation.input_id}",
    )


def _session_visuals(
    observations: tuple[BrainInput, ...],
    *,
    session_id: str,
) -> tuple[BrainInput, ...]:
    """Keep visual evidence inside the Memory/Brain query session."""

    expected = str(session_id or "default")
    return tuple(
        observation
        for observation in observations
        if str(observation.session_id or "default") == expected
    )
