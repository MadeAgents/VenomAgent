# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Pure evidence identity helpers shared by the timeline, brains and memory.

These functions define how a fact or frame is *keyed* across runtime evidence
and durable memory coverage: given an event ref plus capture metadata, compute
the canonical deduplication keys; given summary refs, compute which events and
frames a durable summary already covers.  They hold no state and import
nothing but the standard library, so both ``runtime.content.memory`` and
``main_agent.memory`` may depend on them without cycles.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any


def frame_keys(ref: str, session_id: str, metadata: dict) -> set[str]:
    keys = {str(ref)} if ref else set()
    if metadata.get("capture_id"):
        keys.add("capture:" + json.dumps([session_id, str(metadata.get("capture_source_id") or ""),
                                         str(metadata["capture_id"])], ensure_ascii=False, separators=(",", ":")))
    return keys


def source_coverage(rows: Iterable[dict[str, Any]]) -> tuple[set[str], set[str]]:
    events: set[str] = set()
    frames: set[str] = set()
    for row in rows:
        refs = row.get("refs") if isinstance(row.get("refs"), dict) else row
        records = [refs, *(refs.get("segment_history") or ())]
        for record in records:
            if not isinstance(record, dict):
                continue
            events.update(str(v) for v in record.get("event_ids") or () if v)
            frames.update(str(v) for v in record.get("source_frame_refs") or () if v)
            for frame in record.get("frames") or ():
                if isinstance(frame, dict):
                    frames.update(str(frame[key]) for key in ("source_ref", "capture_ref") if frame.get(key))
    return events, frames
