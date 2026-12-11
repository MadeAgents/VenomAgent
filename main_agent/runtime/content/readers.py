# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Register reads of canonical content; all owners are inside this package."""
from __future__ import annotations

import time

from .agent.settings import AGENT_PARTS


def register_builtin_content(content) -> None:
    registry = content.registry
    registry.register("agent", lambda query: content.agent.select(tuple(query.get("include", AGENT_PARTS))))
    tasks_board, plan_board = content.work.tasks, content.work.plans
    state_owner = content.state
    observations = content.perception.observations
    control_owner, timeline_owner = content.memory.tools, content.memory.timeline

    def session(query):
        return str(query.get("session_id") or "default")

    def frames(query):
        if state_owner.snapshot().visual_available is False:
            return ()
        count = int(query.get("count", 3))
        if count < 0:
            raise ValueError("frame count must be non-negative")
        return observations.visual_batch(session_id=session(query),
            source_id=str(query.get("source_id") or ""),
            anchor_timestamp_ms=int(query.get("anchor_timestamp_ms", time.time() * 1000)),
            count=count or len(observations.visual_window()) or 1,
            max_age_ms=int(query.get("max_age_ms", 3000)))

    def tasks(query):
        return tuple(item for item in tasks_board.snapshot() if item.session_id == session(query))

    def plans(query):
        task_ids = {item.id for item in tasks(query)}
        return tuple(item for item in plan_board.snapshot() if item.task_id in task_ids) if plan_board else ()

    # Component readers are private adapters for brain views, not public sources.
    content.component_readers = {
        "inputs": lambda q: tuple(x for x in observations.recent_inputs() if x.session_id == session(q)),
        "frames": frames, "presence": lambda q: observations.person_presence(session(q)),
        "audio": lambda q: content.perception.audio.read(session_id=session(q), **{
            k: q[k] for k in ("anchor_timestamp_ms", "max_age_ms", "count") if k in q}),
        "tasks": tasks, "plans": plans,
        "state": lambda q: state_owner.snapshot().select(q.get("include")),
        "deliveries": lambda q: state_owner.deliveries.snapshot(session_id=session(q)),
        "timeline": lambda q: timeline_owner.snapshot(session_id=session(q), limit=q.get("limit")),
        "summaries": lambda q: timeline_owner.summaries(session_id=session(q)),
        "summary_coverage": lambda q: timeline_owner.summary_coverage(session(q)),
        "long_term": content.memory.long_term.read,
        "tools": lambda q: control_owner.results_for(str(q.get("scope") or "interaction"),
            task_id=str(q.get("task_id") or ""), session_id=session(q)),
        "missions": lambda q: content.work.missions.snapshot() if content.work.missions else None,
        "reminders": lambda q: content.work.reminders.board(session(q)) if content.work.reminders else None,
        "todo": lambda q: content.work.todo(session(q)),
    }

    async def area(name, query):
        from main_agent.runtime.content.catalog import CONTENT_PARTS
        included = query.pop("include", tuple(CONTENT_PARTS[name]))
        if not isinstance(included, (list, tuple)) or any(x not in CONTENT_PARTS[name] for x in included):
            raise ValueError(f"Invalid {name} components")
        result = {}
        for part in included:
            options = query.get(part, {})
            if not isinstance(options, dict):
                raise ValueError(f"{part} options must be an object")
            if name == "state":
                result[part] = state_value(part, query)
            else:
                component = part
                result[part] = await content.read_component(component, {**query, **options})
        return result

    def state_value(part, query):
        snapshot = state_owner.snapshot()
        if part == "body":
            return snapshot.body_state
        if part == "availability":
            return {"visual_available": snapshot.visual_available,
                "last_visual_frame_at_ms": snapshot.last_visual_frame_at_ms,
                "visual_unavailable_since_ms": snapshot.visual_unavailable_since_ms}
        if part == "issues":
            return snapshot.issues
        if part == "listening":
            return {"user_speaking": snapshot.user_speaking}
        if part == "emotion":
            return dict(snapshot.emotion)
        if part == "actions":
            return {task.id: tasks_board.execution(task.id) for task in tasks(query)
                if task.state == "running" and tasks_board.execution(task.id) is not None}
        if part == "output":
            return state_owner.output_snapshot(session_id=session(query))
        raise KeyError(part)

    def watch_area(name, notify):
        cleanups = []
        if name == "state":
            cleanups.append(state_owner.subscribe(lambda value: notify(session_id="runtime", persisted=False)))
            cleanups.append(tasks_board.subscribe_execution(lambda task_id, value: notify(ref=task_id, persisted=False)))
        elif name == "work":
            cleanups.append(tasks_board.subscribe(lambda task: notify(ref=task.id, session_id=task.session_id,
                revision=tasks_board.revision)))
            if plan_board:
                cleanups.append(plan_board.subscribe(lambda plan: notify(ref=plan.task_id, persisted=False)))
            for store in (content.work.missions, content.work.reminders):
                if store is not None:
                    cleanups.append(store.subscribe(lambda value: notify(session_id="runtime")))
        def close():
            for cleanup in cleanups:
                cleanup()
        return close

    for name in ("perception", "state", "work", "memory"):
        registry.register(name, lambda query, name=name: area(name, query),
            watch=(lambda notify, name=name: watch_area(name, notify)) if name in {"state", "work"} else None)
