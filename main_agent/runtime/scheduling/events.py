# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded change notifications. Content remains in its authoritative owner."""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any
from copy import deepcopy
import json
import re

from main_agent.runtime.content.memory.timeline import RuntimeEvent
from main_agent.tools.schema import check_schema, validate_value
from main_agent.runtime.scheduling.catalog import DEFAULT_EVENTS, EXTERNAL_EVENTS, RETIRED_EVENTS

logger = logging.getLogger(__name__)


class RuntimeSubscription:
    def __init__(self, router: EventRouter, topic: str, filters: Mapping[str, Any], capacity: int,
                 callback: Callable[[RuntimeEvent], None] | None = None, coalesce: bool = True) -> None:
        self._router = router
        self.topic = topic
        self.filters = dict(filters)
        self._capacity = max(1, capacity)
        self._pending: OrderedDict[tuple[str, str, str], RuntimeEvent] = OrderedDict()
        self._wake = asyncio.Event()
        self.closed = False
        self.coalesced = 0
        self.dropped = 0
        self.errors = 0
        self._callback = callback
        self._coalesce = coalesce
        self._sequence = 0
        self.predicate = None

    def _offer(self, topic: str, event: RuntimeEvent) -> None:
        if self.closed or not (topic == self.topic or self.topic == "*"
                               or self.topic.endswith(".*") and topic.startswith(self.topic[:-1])):
            return
        for key, expected in self.filters.items():
            actual = getattr(event, key, event.data.get(key))
            if actual != expected:
                return
        if self.predicate is not None and not self.predicate(event):
            return
        if self._callback is not None:
            # Lifecycle observers only validate facts and enqueue work. Running
            # them at commit avoids losing a terminal transition to conflation.
            try:
                result = self._callback(event)
                if inspect.isawaitable(result):
                    if inspect.iscoroutine(result):
                        result.close()
                    raise TypeError("Runtime subscription callbacks must be synchronous")
            except Exception:
                self.errors += 1
                logger.exception("Runtime subscriber failed for %s", topic)
            return
        # Notifications may collapse. Timeline facts and durable Memory receipts
        # do not live in this queue and are never discarded by this policy.
        # Independent content sources must not overwrite each other's wakeups.
        key = (topic, event.session_id, event.ref)
        if not self._coalesce:
            self._sequence += 1
            key = (topic, event.session_id, str(self._sequence))
        if key in self._pending:
            self._pending.pop(key)
            self.coalesced += 1
        elif len(self._pending) >= self._capacity:
            self._pending.popitem(last=False)
            self.dropped += 1
        self._pending[key] = event
        self._wake.set()

    async def get(self) -> RuntimeEvent:
        if self._callback is not None:
            raise RuntimeError("Callback subscriptions do not have a notification queue")
        while True:
            if self.closed:
                raise StopAsyncIteration
            if self._pending:
                return self._pending.popitem(last=False)[1]
            self._wake.clear()
            await self._wake.wait()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._pending.clear()
        self._router._subscriptions.discard(self)
        self._wake.set()

    def __aiter__(self) -> RuntimeSubscription:
        return self

    async def __anext__(self) -> RuntimeEvent:
        return await self.get()

    def __enter__(self) -> RuntimeSubscription:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class EventRouter:
    def __init__(self) -> None:
        self._subscriptions: set[RuntimeSubscription] = set()
        self._closed = False
        self._definitions = {name: {"kind": "event", "name": name, "description": description,
            "schema": {"type": "object"}, "options_schema": {"type": "object"},
            "builtin": True, "triggerable": name != "memory.changed",
            "category": "external" if name in EXTERNAL_EVENTS else "internal"}
            for name, description in DEFAULT_EVENTS.items()}

    def declare(self, name: str, description: str, schema: dict) -> dict:
        if self._closed:
            raise RuntimeError("Runtime event router is closed")
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+", name)
                or name in RETIRED_EVENTS or name.startswith("media.")):
            raise ValueError("Event requires a semantic dotted name; content/media refresh events are not supported")
        if name in DEFAULT_EVENTS:
            raise ValueError("Built-in events are declared and emitted by their existing owners")
        if not str(description or "").strip() or schema.get("type") != "object":
            raise ValueError("Declare the event's cause/purpose and an object payload schema")
        check_schema(schema)
        json.dumps(schema, allow_nan=False)
        declaration = {"kind": "event", "name": name, "description": str(description).strip(),
            "schema": deepcopy(schema), "options_schema": {"type": "object"},
            "builtin": False, "triggerable": True, "category": "internal"}
        previous = self._definitions.get(name)
        if previous is not None and previous != declaration:
            raise ValueError(f"Event already declared with a different contract: {name}")
        self._definitions[name] = declaration
        return deepcopy(declaration)

    def definition(self, name: str) -> dict:
        if name not in self._definitions:
            raise KeyError(f"Event is not declared: {name}")
        return deepcopy(self._definitions[name])

    def catalog(self) -> tuple[dict, ...]:
        return tuple(deepcopy(row) for row in self._definitions.values())

    def subscribe(self, topic: str, filters: Mapping[str, Any] | None = None, *, capacity: int = 64,
                  callback: Callable[[RuntimeEvent], None] | None = None, coalesce: bool = True) -> RuntimeSubscription:
        if self._closed:
            raise RuntimeError("Runtime event router is closed")
        if topic != "*" and not topic.endswith(".*"):
            self.definition(topic)
        subscription = RuntimeSubscription(self, topic, filters or {}, capacity, callback, coalesce)
        self._subscriptions.add(subscription)
        return subscription

    def validate(self, topic: str, event: RuntimeEvent) -> None:
        if self._closed:
            raise RuntimeError("Runtime event router is closed")
        definition = self.definition(topic)
        if not definition["builtin"]:
            json.dumps(event.data, allow_nan=False)
            validate_value(event.data, definition["schema"])

    def publish(self, topic: str, event: RuntimeEvent) -> None:
        self.validate(topic, event)
        for subscription in tuple(self._subscriptions):
            subscription._offer(topic, event)

    def close(self) -> None:
        self._closed = True
        for subscription in tuple(self._subscriptions):
            subscription.close()

    def snapshot(self) -> dict[str, int]:
        return {"subscribers": len(self._subscriptions),
                "pending": sum(len(s._pending) for s in self._subscriptions),
                "coalesced": sum(s.coalesced for s in self._subscriptions),
                "dropped": sum(s.dropped for s in self._subscriptions),
                "subscriber_errors": sum(s.errors for s in self._subscriptions)}
