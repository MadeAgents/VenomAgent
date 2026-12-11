# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass

from main_agent.runtime.content.work.contracts import TERMINAL_TASK_STATES
from main_agent.runtime.content.work.tasks import TaskBoard, TaskStateError


@dataclass(frozen=True)
class TaskSupplement:
    """An accepted task input or subscribed system event."""

    text: str
    session_id: str
    timestamp_ms: int
    # Original input time for object recall; zero means unavailable. The
    # delivery timestamp keeps its existing scheduling/display semantics.
    source_timestamp_ms: int = 0
    # Non-empty only after a declared event passed this owner's subscription.
    event_name: str = ""
    interrupt: bool = False


class TaskInbox:
    """Keep bounded accepted inputs without blocking ingress."""

    def __init__(self, task_board: TaskBoard, *, window_size: int = 8) -> None:
        self._tasks = task_board
        self._window_size = max(1, int(window_size))
        self._items: dict[str, deque[TaskSupplement]] = {}
        self._change_sink = None
        self._subscriptions: set[TaskInputSubscription] = set()
        self._published = 0

    def set_change_sink(self, sink) -> None:
        self._change_sink = sink

    def subscribe(self, task_id: str, *, session_id: str) -> TaskInputSubscription:
        task = self._tasks.get(task_id)
        if task is None or task.session_id != session_id:
            raise TaskStateError("Unknown task in this session")
        subscription = TaskInputSubscription(self, task_id, self._window_size)
        self._subscriptions.add(subscription)
        return subscription

    def drop(self, task_id: str) -> None:
        self._items.pop(task_id, None)
        for subscription in tuple(self._subscriptions):
            if subscription.task_id == task_id:
                subscription.close()

    def append(
        self,
        task_id: str,
        text: str,
        *,
        session_id: str = "default",
        timestamp_ms: int = 0,
        source_timestamp_ms: int = 0,
        event_name: str = "",
        interrupt: bool = False,
    ) -> TaskSupplement:
        task_id = str(task_id or "").strip()
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskStateError(f"Unknown task: {task_id}")
        if task.session_id != session_id:
            raise TaskStateError("Task input must belong to the task's session")
        if task.state in TERMINAL_TASK_STATES:
            raise TaskStateError(f"Task {task.id} is terminal")
        content = str(text or "").strip()
        if not content:
            raise ValueError("task supplement requires content")
        if not isinstance(interrupt, bool):
            raise ValueError("interrupt must be a boolean")
        supplement = TaskSupplement(
            text=content,
            session_id=str(session_id or "default"),
            timestamp_ms=int(timestamp_ms or time.time() * 1000),
            source_timestamp_ms=max(0, int(source_timestamp_ms or 0)),
            event_name=event_name,
            interrupt=interrupt,
        )
        self._items.setdefault(
            task.id,
            deque(maxlen=self._window_size),
        ).append(supplement)
        self._published += 1
        if self._change_sink is not None:
            self._change_sink(task, supplement)
        if task.state == "running":
            for subscription in tuple(self._subscriptions):
                if subscription.task_id == task_id:
                    subscription.offer(supplement)
        return supplement

    def snapshot(self, task_id: str | None = None) -> tuple[TaskSupplement, ...] | dict[str, int]:
        if task_id is not None:
            return tuple(self._items.get(str(task_id or ""), ()))
        return {
            "published": self._published,
            "task_count": len(self._items),
            "supplement_count": sum(len(items) for items in self._items.values()),
        }


class TaskInputSubscription:
    """Private executor notification; never a public Runtime event."""

    def __init__(self, owner: TaskInbox, task_id: str, capacity: int) -> None:
        self.owner, self.task_id = owner, task_id
        self._queue: asyncio.Queue[TaskSupplement | None] = asyncio.Queue(capacity)
        self.closed = False

    def offer(self, supplement: TaskSupplement) -> None:
        if not self.closed:
            if self._queue.full():
                self._queue.get_nowait()
            self._queue.put_nowait(supplement)

    async def get(self) -> TaskSupplement:
        value = await self._queue.get()
        if value is None:
            raise asyncio.CancelledError
        return value

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.owner._subscriptions.discard(self)
            while not self._queue.empty():
                self._queue.get_nowait()
            self._queue.put_nowait(None)
