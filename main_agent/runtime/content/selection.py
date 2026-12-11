# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Content selections and snapshot projection; no event routing or Runtime calls."""
from dataclasses import replace
from copy import deepcopy
import time
from main_agent.tools import InvocationContext
from .state import RuntimeStateSnapshot
from .catalog import CONTENT_PARTS
from .agent.settings import DEFAULT_AGENT_PARTS
from main_agent.tools.schema import validate_value


def owner_key(context):
    return context.scope, context.session_id, context.task_id


class ContentSelection:
    def __init__(self, content, views):
        self.content, self.views = content, views
        self._content, self._explicit = {}, {}
        self._closed = False

    def rules(self, context) -> dict[str, dict]:
        defaults = {
            "perception": {"include": ["inputs", "frames", "presence"]},
            "state": {}, "work": {}, "memory": {},
        } if context.scope in {"task", "interaction"} else {
            "perception": {"include": ["inputs", "frames", "presence"]},
            "state": {}, "work": {},
        } if context.scope == "visual" else {}
        if context.scope in DEFAULT_AGENT_PARTS:
            defaults["agent"] = {"include": list(DEFAULT_AGENT_PARTS[context.scope])}
        return self._content.get(owner_key(context), defaults)


    def component_options(self, context, name):
        if name == "agent":
            return self.rules(context).get(name)
        # Private brain adapters project area selections; these are not public aliases.
        components = {part: (area, part) for area, parts in CONTENT_PARTS.items() for part in parts}
        components.update({"memory": ("memory", "long_term"), "state": ("state", None),
            "deliveries": ("state", "output"), "progress": ("state", "actions"),
            "tools": ("memory", "timeline"), "summary_coverage": ("memory", "summaries"),
            "task_inputs": ("work", "tasks"), "task_notes": ("work", "tasks")})
        if name not in components:
            return self.rules(context).get(name)
        area, part = components[name]
        selected = self.rules(context).get(area)
        if selected is None or part is not None and part not in selected.get("include", CONTENT_PARTS[area]):
            return None
        return dict(selected.get(part, {})) if part is not None else dict(selected)


    def select_content(self, context, name, *, action="subscribe", options=None):
        if self._closed:
            raise RuntimeError("Content selection is closed")
        if action not in {"subscribe", "unsubscribe"}:
            raise ValueError("Use subscribe/unsubscribe")
        if options is not None and not isinstance(options, dict):
            raise ValueError("Subscription options must be an object")
        options = deepcopy(options or {})
        key = owner_key(context)
        if name in {"interaction", "task"}:
            raise ValueError("Subscribe to the content partitions listed in the catalog, not an aggregate view")
        if name not in self.content.registry.snapshot():
            raise KeyError(f"Unknown content: {name}")
        declaration = next(row for row in self.content.registry.catalog() if row["name"] == name)
        validate_value(options, declaration["options_schema"])
        for field in ("session_id", "task_id", "scope"):
            if field in options:
                raise ValueError("Content selection inherits the caller's session/task/scope")
        rules = deepcopy(self.rules(context))
        if action == "unsubscribe":
            rules.pop(name, None)
            self._explicit.setdefault(key, set()).discard(name)
        else:
            rules[name] = options
            self._explicit.setdefault(key, set()).add(name)
        self._content[key] = rules
        return {"kind": "content", "name": name, "action": action}

    async def load_custom(self, context):
        values = {}
        for name, options in tuple(self.rules(context).items()):
            if name not in CONTENT_PARTS and name != "agent":
                try:
                    values[name] = await self.content.read(name, {**options, "session_id": context.session_id,
                        "task_id": context.task_id, "scope": context.scope})
                except Exception as exc:
                    values[name] = {"error": "content_unavailable", "message": str(exc)}
        if "perception" in self._explicit.get(owner_key(context), ()):
            selected = self.rules(context).get("perception", {})
            if "audio" in selected.get("include", CONTENT_PARTS["perception"]):
                values["perception"] = await self.content.read("perception", {
                    **selected, "include": ["audio"], "session_id": context.session_id})
        if context.scope == "interaction" and self.component_options(context, "todo") is not None:
            values["work"] = {"todo": await self.views.read_component("todo", {"session_id": context.session_id})}
        return values


    async def collect_configured(self, context):
        values = {}
        for name in sorted(self._explicit.get(owner_key(context), ())):
            if name != "agent" and name in self.rules(context):
                try:
                    values[name] = await self.content.read(name, {**self.rules(context)[name],
                        "session_id": context.session_id, "task_id": context.task_id, "scope": context.scope})
                except Exception as exc:
                    values[name] = {"error": "content_unavailable", "message": str(exc)}
        if context.scope == "task" and self.component_options(context, "tasks") is not None:
            # Executor-private notes are not a public content source or subscription.
            task = self.content.work.tasks.get(context.task_id)
            if task is not None and task.session_id == context.session_id:
                values["task_notes"] = self.content.work.tasks.notes_for(task.id)
        return values


    def project(self, view, context, custom, views):
        selected = {name: options for name in (
            "inputs", "frames", "presence", "state", "tasks", "plans", "missions", "reminders",
            "memory", "timeline", "summaries", "summary_coverage", "tools", "deliveries", "task_inputs", "task_notes")
            if (options := self.component_options(context, name)) is not None}
        changes = {"subscribed_content": custom}
        fields = {
            "inputs": ("inputs", ()), "frames": ("frames", ()), "timeline": ("events", ()),
            "summaries": ("summaries", ()), "tools": ("tool_results", ()),
            "plans": ("plans", ()), "missions": ("missions", None), "reminders": ("reminders", None),
            "memory": ("memory", None), "presence": ("person_presence", None),
            "deliveries": ("deliveries", ()), "task_inputs": ("supplements", ()),
            "state": ("state", RuntimeStateSnapshot()),
        }
        for source, (field, empty) in fields.items():
            if source not in selected and hasattr(view, field):
                changes[field] = empty
        if "state" in selected:
            included = selected["state"].get("include", CONTENT_PARTS["state"])
            changes["state"] = view.state.select(included)
        if self.component_options(context, "progress") is None:
            if hasattr(view, "executions"):
                changes.update(executions={}, task_tools={})
            if hasattr(view, "execution_text"):
                changes.update(execution_text="", execution_phase="")
        if "tools" not in selected and hasattr(view, "task_tools"):
            changes["task_tools"] = {}
        if "frames" not in selected:
            for field in ("frame_events", "start_snapshot"):
                if hasattr(view, field):
                    changes[field] = () if field == "frame_events" else None
        elif selected["frames"]:
            options = selected["frames"]
            count = int(options.get("count", 3)) or len(views.content.perception.observations.visual_window()) or 1
            changes["frames"] = views.visual_batch(session_id=context.session_id,
                source_id=str(options.get("source_id") or ""),
                anchor_timestamp_ms=int(options.get("anchor_timestamp_ms", time.time() * 1000)),
                count=count, max_age_ms=int(options.get("max_age_ms", 3000)))
        if "plans" not in selected and hasattr(view, "plan"):
            changes["plan"] = None
        if "task_notes" not in selected:
            if hasattr(view, "notes"):
                changes["notes"] = ()
            if hasattr(view, "task_notes"):
                changes["task_notes"] = {}
        if "tasks" not in selected and hasattr(view, "tasks"):
            changes.update(tasks=(), recent_completed=(), recent_failed=(), task_elapsed_ms={},
                           task_created_ms={}, task_finished_ms={}, executions={}, task_tools={})
        if "timeline" not in selected and hasattr(view, "navigation_ranges"):
            changes["navigation_ranges"] = ()
        return replace(view, **changes)


    def close_content(self):
        self._closed = True
        self._content.clear()
        self._explicit.clear()

    def forget_content(self, task_id):
        for mapping in (self._content, self._explicit):
            for key in tuple(mapping):
                if key[0] == "task" and key[2] == task_id:
                    mapping.pop(key, None)
