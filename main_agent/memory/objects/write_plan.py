# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Retain accepted chunk mutations across retries; never replan partial writes."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path
from dataclasses import asdict

from main_agent.memory.storage.frames import FrameWrite
from main_agent.memory.objects.model import ObjectMemoryRecord
from main_agent.memory.storage.objects import ObjectUpdate


class ObjectWritePlan:
    def __init__(self, store, session_id, segment_id):
        root = Path(store.index.path if hasattr(store, "index") else store.path).parent
        # Store identity prevents accidental replay into another collection/database.
        scope = store.index.scope if hasattr(store, "index") else str(store.path.resolve())
        key = hashlib.sha256(json.dumps([scope, store.namespace, session_id, segment_id]).encode()).hexdigest()
        self.path = root / "object-write-plans" / (key + ".json")

    def load(self):
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else None

    def _write(self, value):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(temp, self.path)
                break
            except PermissionError as exc:
                # Windows scanners may briefly hold a just-written destination.
                if os.name != "nt" or exc.winerror not in {5, 32} or attempt == 4:
                    raise
                time.sleep(.05 * (attempt+1))

    def save(self, creates, updates, images):
        self._write({"creates": [row.to_dict() for row in creates],
                     "updates": [asdict(row) for row in updates],
                     "images": [{**asdict(row), "data": base64.b64encode(row.data).decode()} for row in images]})

    def operations(self, value):
        return ([ObjectMemoryRecord.parse(row) for row in value["creates"]],
                [ObjectUpdate(**{**row, "record": ObjectMemoryRecord.parse(row["record"])}) for row in value["updates"]],
                [FrameWrite(**{**row, "data": base64.b64decode(row["data"])}) for row in value["images"]])

    def complete(self, ids):
        # Compact receipt permits replay after the original record was updated.
        self._write({"complete": True, "ids": ids})
