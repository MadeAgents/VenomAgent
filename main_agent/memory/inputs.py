# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Original user evidence retained through deferred decisions and tool rounds."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from main_agent.contracts import BrainInput


@dataclass(frozen=True)
class SourceSnapshot:
    source_snapshot_ref: str
    source_input_id: str
    input_text: str
    source_timestamp_ms: int
    session_id: str
    capture_source_id: str
    source_frame_refs: tuple[str, ...]
    location_context: dict[str, Any]
    speaker: dict[str, Any]
    frames: tuple[BrainInput, ...] = ()


def freeze_source(source: BrainInput, frames=()) -> SourceSnapshot:
    ts = int(source.metadata.get("speech_start_timestamp_ms") or source.timestamp_ms)
    refs = tuple(str(ref) for ref in source.metadata.get("source_frame_refs", ()) if ref)
    eligible = [frame for frame in frames if frame.image is not None
                and frame.session_id == source.session_id and frame.timestamp_ms <= ts]
    anchored = [frame for frame in eligible if str(frame.metadata.get("capture_id") or frame.image.id) in refs]
    if source.image is not None and source.timestamp_ms <= ts:
        anchored.append(source)
    selected = anchored or [frame for frame in eligible if ts - frame.timestamp_ms <= 10000][-1:]
    # An explicit speech anchor never drifts to a newer visual window.
    if refs and not anchored:
        selected = []
    selected = [replace(frame, metadata=deepcopy(frame.metadata),
        image=replace(frame.image, value=deepcopy(frame.image.value), metadata=deepcopy(frame.image.metadata)))
        for frame in selected[-3:]]
    selected_refs = tuple(str(frame.metadata.get("capture_id") or frame.image.id) for frame in selected)
    metadata = source.metadata
    location = metadata.get("location_context") or (selected[-1].metadata.get("location_context") if selected else {}) or {}
    return SourceSnapshot(
        "source:" + source.session_id + ":" + source.input_id,
        source.input_id, str(source.text.value or "") if source.text else "", ts,
        source.session_id, str(metadata.get("capture_source_id") or
            (selected[-1].metadata.get("capture_source_id") if selected else "") or ""),
        refs or selected_refs, deepcopy(location),
        {key: deepcopy(metadata[key]) for key in (
            "subject_id", "speaker_id", "person_id", "speaker", "speaker_identity", "recognized_people", "speaker_mapping") if key in metadata},
        tuple(selected),
    )
