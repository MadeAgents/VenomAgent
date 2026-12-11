# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Explicitly published long-term retrieval snapshots, without retrieval callbacks."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, is_dataclass, replace


def memory_scope(query):
    identities = set()
    observations = [*(query.get("identity_observations") or ()), *(
        face for frame in query.get("visual_frames") or () if isinstance(frame, dict)
        for face in frame.get("faces") or ())]
    for item in observations:
        if isinstance(item, dict) and item.get("person_id"):
            identities.add(tuple(str(item.get(key) or "") for key in (
                "identity_store_id", "person_id", "identity_revision", "identity_status")))
    return (str(query.get("session_id") or "default"),
            tuple(sorted(str(p) for p in query.get("people") or ())), tuple(sorted(identities)))


@dataclass
class MemorySnapshot:
    value: object = None
    failure: object = None
    generation: int = -1


class LongTermSnapshots:
    def __init__(self):
        self._entries = OrderedDict()

    def entry(self, query):
        key = memory_scope(query)
        if key not in self._entries:
            self._entries[key] = MemorySnapshot()
        self._entries.move_to_end(key)
        return self._entries[key]

    def read(self, query):
        entry = self._entries.get(memory_scope(query))
        if entry is None:
            return {}
        value = deepcopy(entry.value if entry.value is not None else entry.failure)
        if entry.failure is not None and entry.value is not None and is_dataclass(value) and hasattr(value, "status"):
            value = replace(value, status="stale", error="Memory refresh unavailable; using the previous complete snapshot.")
        return value if value is not None else {}

    def publish(self, query, value, *, generation=0, failed=False):
        entry = self.entry(query)
        if failed:
            entry.failure = deepcopy(value)
        else:
            entry.value, entry.generation = deepcopy(value), generation
            entry.failure = None

    def drop(self, key):
        self._entries.pop(key, None)
