# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Canonical bounded tool receipts; execution writes, brain views read."""
from collections import defaultdict, deque


class ToolHistory:
    def __init__(self):
        self.records = defaultdict(lambda: deque(maxlen=24))

    def append(self, context, call, result):
        self.records[context.scope, context.task_id, context.session_id].append((call, result))

    def results_for(self, scope, *, task_id="", session_id=""):
        return tuple(pair for (owner, task, session), pairs in self.records.items()
                     if owner == scope and task == task_id and (not session_id or session == session_id) for pair in pairs)

    def drop(self, scope, *, task_id=""):
        for key in tuple(self.records):
            if key[:2] == (scope, task_id):
                self.records.pop(key, None)
