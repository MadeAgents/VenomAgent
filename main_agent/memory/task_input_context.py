# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Track task inputs actually delivered to Pi across supplements and resumes."""
from __future__ import annotations


from main_agent.tools import InvocationContext


class TaskInputContext:
    def __init__(self):
        self._contexts = {}
        self._consumed = {}

    def consumed(self, task, supplement):
        return supplement in self._consumed.get(task.id, ())

    def pending(self, task, supplements):
        return tuple(item for item in supplements
                     if item.session_id == task.session_id and not self.consumed(task, item))

    def mark_consumed(self, task, supplements):
        items = self._consumed.setdefault(task.id, [])
        for item in supplements:
            if item not in items:
                items.append(item)
        # TaskInbox retains eight; keep enough for its opening snapshot and
        # the simultaneously subscribed delivery of the same inputs.
        self._consumed[task.id] = items[-16:]

    def begin_prompt(self, task, *, supplement=None, resumed=False):
        if supplement is not None or not resumed or task.id not in self._contexts:
            timestamp = max(0, int(supplement.source_timestamp_ms if supplement is not None
                                   else task.source_timestamp_ms or 0))
            self._contexts[task.id] = InvocationContext(scope="task", task_id=task.id,
                session_id=task.session_id, input_text=supplement.text if supplement is not None else task.content,
                source_timestamp_ms=timestamp)
        return ""

    def context_for(self, task, turn_id):
        source = self._contexts.get(task.id)
        return InvocationContext(scope="task", task_id=task.id, session_id=task.session_id, turn_id=turn_id,
            input_text=source.input_text if source else task.content,
            source_timestamp_ms=source.source_timestamp_ms if source else int(task.source_timestamp_ms or 0))

    def forget(self, task_id):
        self._contexts.pop(task_id, None)
        self._consumed.pop(task_id, None)
