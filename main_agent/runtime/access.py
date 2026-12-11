# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Unified reads delegate to existing owners; no second content store."""
from __future__ import annotations

import time
from typing import Any
from main_agent.tools import InvocationContext, ToolResult
from main_agent.runtime.scheduling.events import RuntimeSubscription
from main_agent.runtime.content.memory.timeline import RuntimeEvent
from main_agent.runtime.content.registry import ContentWriteResult


class RuntimeAccess:
    def catalog_list(self, kind=None, query="") -> tuple[dict, ...]:
        if kind not in {None, "content", "event", "tool"}:
            raise ValueError("Catalog kind must be content, event or tool")
        if kind == "tool":
            rows = self.control._tools.registry.catalog()
        else:
            rows = ((*self.contents.catalog(), *self.events.catalog()) if kind is None else
                    self.contents.catalog() if kind == "content" else self.events.catalog())
        return tuple(row for row in rows if (kind == "tool" or row["name"] not in {"interaction", "task"})
                     and (not query or query.casefold() in (row["name"] + row["description"]).casefold()))

    def event_register(self, name, description, schema):
        return self.events.declare(name, description, schema)

    def event_publish(self, name, data, *, context: InvocationContext):
        if self.events.definition(name)["builtin"]:
            raise ValueError("Built-in facts are emitted by existing owners after their real operations")
        event = RuntimeEvent(name, int(time.time() * 1000), context.session_id,
                             context.task_id, dict(data))
        self.publish(name, event)
        return {"published": True, "name": name}

    def subscription_update(self, kind, name, *, context: InvocationContext, action="subscribe", options=None, wake=None):
        return self.subscriptions.update(context, kind, name, action=action, options=options, wake=wake)

    def _wake_subscriber(self, context, name, event):
        if context.scope == "interaction":
            if self._reminder_event_routed(event):
                return  # The protected reminder turn carries the same source event.
            if (name == "user.input" or name.startswith("visual.") or
                    name in {"task.state_changed", "task.execution_changed", "runtime.issue", "scheduling.review"}
                    or name == "device.state_changed" and "issue" in event.data):
                return  # Existing semantic routes already deliver these wakes.
            from main_agent.contracts import BrainInput
            source = BrainInput(input_id="event:" + event.id, session_id=context.session_id,
                embodiment_id="runtime", timestamp_ms=event.timestamp_ms, trigger="manual",
                text=None, image=None, audio=None,
                metadata={"system_origin": True, "subscribed_event": {
                    "name": name, "kind": event.kind, "ref": event.ref,
                    "occurred_at_sec": event.timestamp_ms // 1000, "data": event.data}})
            self.reviews.request("event:" + name, source)
        elif context.scope == "task":
            task = self.task_board.get(context.task_id)
            if task is not None and task.state in {"queued", "running", "paused"}:
                if self.task_inputs is None:
                    raise RuntimeError("Task event delivery requires the existing TaskInbox")
                import asyncio
                delivery = asyncio.create_task(self._deliver_task_event(context, name, event),
                                               name="task-event:" + task.id)
                self._task_event_deliveries.add(delivery)
                delivery.add_done_callback(self._task_event_deliveries.discard)
        else:
            raise ValueError("This owner must supply its own event wake callback")

    async def _deliver_task_event(self, context, name, event) -> None:
        if self._closed:
            return
        import json
        await self.execute("task_manage", {"task_id": context.task_id, "action": "supplement",
            "content": "系统订阅事件（不是用户指令）：" + json.dumps(
                {"name": name, "kind": event.kind, "ref": event.ref,
                 "occurred_at_sec": event.timestamp_ms // 1000, "data": event.data},
                ensure_ascii=False, default=str), "interrupt": False},
            context=InvocationContext(scope="interaction", session_id=context.session_id,
                source_timestamp_ms=event.timestamp_ms, source_input_id=event.id,
                decision_context={"subscribed_event": {"name": name, "id": event.id}}))

    def _task_input_changed(self, task, supplement) -> None:
        self.content_changed("work", ref=task.id, session_id=supplement.session_id, persisted=False)

    def _publish_state(self, snapshot) -> None:
        from main_agent.runtime.content.memory.timeline import RuntimeEvent
        if self._closed:
            return
        device = snapshot.visual_available, snapshot.body_state
        if device != getattr(self, "_published_device_state", (None, "")):
            self._published_device_state = device
            self.publish("device.state_changed", RuntimeEvent("device.state_changed",
                int(time.time() * 1000), self.dispatch.session_id,
                data={"visual_available": device[0], "body_state": device[1]}))
        output = snapshot.agent_speaking, snapshot.output_muted, snapshot.agent_output_status
        if output != getattr(self, "_published_output_state", (False, False, "idle")):
            self._published_output_state = output
            self.publish("output.state_changed", RuntimeEvent("output.state_changed",
                int(time.time() * 1000), self.dispatch.session_id,
                data={"agent_speaking": output[0], "muted": output[1], "status": output[2]}))

    def report_device_capabilities(self, **data) -> None:
        self.publish("device.capabilities_changed", RuntimeEvent("device.capabilities_changed",
            int(time.time() * 1000), self.dispatch.session_id, data=data), record=True)

    async def read(self, source: str, query: dict[str, Any] | None = None) -> Any:
        return await self.views.read_area(source, query)

    def register_content(self, source: str, reader, writer=None, *, watch=None, description="", schema=None, options_schema=None):
        """Register an owner's read/write capabilities and optional commit feed.

        Returns an idempotent unregister function. No identity or model wake is
        created. Readers and writers receive one query/operation dictionary.
        """
        if self._closed:
            raise RuntimeError("Runtime is closed")
        return self.contents.register(source, reader, writer, watch=watch, description=description, schema=schema, options_schema=options_schema)

    def content_sources(self) -> dict[str, dict[str, bool]]:
        return self.contents.snapshot()

    def register_tools(self, provider) -> tuple[str, ...]:
        """Use the existing SDK ToolSpec/provider contract and shared registry."""
        from main_agent.tools.sdk import register_sdk_tools
        if self._closed:
            raise RuntimeError("Runtime is closed")
        provider_id = str(getattr(provider, "provider_id", "") or "").strip()
        if any(spec.provider_id == provider_id for spec in self.control._tools.registry.all_specs()):
            raise ValueError(f"Tool provider already registered: {provider_id}")
        names = register_sdk_tools(self.control._tools.registry, provider)
        self.report_device_capabilities(provider_id=provider_id, action="registered", tools=list(names))
        return names

    def unregister_tools(self, provider_id: str) -> tuple[str, ...]:
        from main_agent.tools.sdk import unregister_sdk_tools
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if not str(provider_id or "").strip() or str(provider_id).strip() == "builtin":
            raise ValueError("unregister_tools requires a non-builtin provider_id")
        names = unregister_sdk_tools(self.control._tools.registry, str(provider_id).strip())
        if names:
            self.report_device_capabilities(provider_id=provider_id, action="unregistered", tools=list(names))
        return names

    async def write(self, source: str, operation: dict[str, Any]) -> ContentWriteResult:
        if self._closed:
            raise RuntimeError("Runtime is closed")
        return await self.contents.write(source, operation)

    def content_changed(self, source: str, **metadata) -> dict:
        """Internal content commit metadata; no event or brain wake is generated."""
        return self.contents.notify(source, **metadata)

    def publish(self, topic: str, event: RuntimeEvent, *, record: bool = False) -> RuntimeEvent:
        """Route an event, optionally retaining it in the existing timeline."""
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if not topic or not isinstance(event, RuntimeEvent):
            raise ValueError("publish requires a topic and RuntimeEvent")
        # Validate declarations before recording, so rejected publication leaves no fact.
        self.events.validate(topic, event)
        segment = self.timeline.append(event) if record else None
        self.events.publish(topic, event)
        if segment is not None:
            self._submit_segment(segment)
        return event

    def subscribe(self, topic: str, filters: dict[str, Any] | None = None, *, capacity: int = 64,
                  callback=None, coalesce: bool = True) -> RuntimeSubscription:
        return self.events.subscribe(topic, filters, capacity=capacity, callback=callback, coalesce=coalesce)

    async def execute(self, name: str, arguments: dict[str, Any] | None = None, *,
                      context: InvocationContext) -> ToolResult:
        """Use existing scope/context and the same tool receipt path as brains."""
        from main_agent.tools import ToolCall
        if self._closed:
            raise RuntimeError("Runtime is closed")
        return await self.control.execute(ToolCall.create(name, arguments), context)
