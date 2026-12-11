# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Canonical content and business stores; callers supply changes, never readers."""
import inspect
from types import SimpleNamespace

from .agent.settings import AgentPrompt
from .memory.snapshots import LongTermSnapshots
from .memory.tools import ToolHistory
from .perception.media import AudioWindow
from .registry import ContentRegistry, ContentWriteResult
from .work.store import WorkContent


class ContentStore:
    def __init__(self, tasks, observations, timeline, state, *, plans=None, missions=None,
                 reminders=None, inputs=None, frames=None, deferred=None, tools=None, agent=None):
        self.perception = SimpleNamespace(observations=observations, audio=AudioWindow(), deferred=deferred)
        self.state = state
        self.work = WorkContent(tasks, plans, missions, reminders, inputs, frames)
        self.memory = SimpleNamespace(timeline=timeline, long_term=LongTermSnapshots(), tools=tools or ToolHistory())
        self.agent = agent or AgentPrompt()
        self.registry = ContentRegistry()
        from .readers import register_builtin_content
        register_builtin_content(self)
        for area in ("perception", "state", "work", "memory"):
            self.registry.bind_writer(area, lambda operation, area=area: self.write(area, operation))

    async def read_component(self, name, query=None):
        reader = self.component_readers.get(name)
        if reader is None:
            return await self.registry.read(name, query)
        value = reader(dict(query or {}))
        return await value if inspect.isawaitable(value) else value

    async def read(self, area, query=None):
        return await self.registry.read(area, query)

    def put_todo(self, session_id, markdown):
        self.work.put_todo(session_id, markdown)
        self.registry.notify("work", session_id=session_id, persisted=False)

    async def write(self, area, operation):
        operation = dict(operation)
        action = operation.pop("action", "")
        session_id = str(operation.pop("session_id", "default"))
        if area == "work" and action == "set_todo":
            self.work.put_todo(session_id, operation["markdown"])
            value = self.work.todo(session_id)
        elif area == "work" and action == "supplement":
            if self.work.inputs is None:
                raise RuntimeError("Task inputs are not configured")
            value = self.work.inputs.append(session_id=session_id, **operation)
        elif area == "work" and action == "note":
            value = await self.work.tasks.add_note(session_id=session_id, **operation)
        elif area == "memory" and action == "publish_snapshot":
            query = {**operation.pop("query", {}), "session_id": session_id}
            self.memory.long_term.publish(query, **operation)
            value = self.memory.long_term.read(query)
        elif area == "state" and action == "set_output_muted":
            self.state.set_output_muted(**operation)
            value = self.state.output_snapshot(session_id=session_id)
        elif area == "state" and action == "note_output":
            self.state.note_agent_output(**operation)
            value = self.state.output_snapshot(session_id=session_id)
        elif area == "state" and action == "finish_output":
            self.state.finish_agent_output(**operation)
            value = self.state.output_snapshot(session_id=session_id)
        elif area == "perception" and action == "append_audio":
            value = self.perception.audio.append(**operation)
        else:
            raise ValueError(f"Unsupported {area} write action: {action}")
        return ContentWriteResult(value=value, changed=True, session_id=session_id, persisted=False)
