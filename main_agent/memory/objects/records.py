# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Construct records only from framework-owned input, identity and media."""
from __future__ import annotations

import base64
import hashlib
import math
from copy import deepcopy

from main_agent.memory.storage.frames import FrameWrite
from main_agent.memory.objects.model import ObjectMemoryRecord


def has_coordinates(location: dict | None) -> bool:
    if (not location or location.get("valid") is not True
            or not location.get("map_id") or not location.get("coordinate_frame")):
        return False
    pose = location.get("observer_pose") or location.get("pose") or {}
    return isinstance(pose, dict) and all(
        isinstance(pose.get(key), (int, float)) and not isinstance(pose[key], bool)
        and math.isfinite(pose[key]) for key in ("x_m", "y_m"))


def capture_location(frame, max_age_ms: int) -> dict | None:
    location = frame.metadata.get("location_context") or {}
    sampled = location.get("nav_sample_ts_ms") or location.get("pose_timestamp_ms")
    if (location.get("valid") is not True or type(sampled) is not int
            or abs(frame.timestamp_ms - sampled) > max_age_ms):
        return None
    keys = ("valid", "map_id", "coordinate_frame", "observer_pose", "pose")
    return deepcopy({**{key: location[key] for key in keys if key in location}, "nav_sample_ts_ms": sampled})


def prepare_frame(frame, namespace: str) -> FrameWrite:
    raw = frame.image.value
    if isinstance(raw, dict):
        raw = raw.get("raw_image_data_url") or raw.get("image_data_url")
    if isinstance(raw, (bytes, bytearray)):
        data, mime = bytes(raw), "image/jpeg"
    elif isinstance(raw, str) and raw.startswith("data:image/") and ";base64," in raw:
        header, encoded = raw.split(",", 1)
        data, mime = base64.b64decode(encoded, validate=True), header[5:].split(";", 1)[0]
    else:
        raise ValueError("an original inline image is required")
    if not data or mime not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise ValueError("invalid source image")
    # Namespace and content prevent another capture/retry overwriting this image.
    identity = "\0".join((namespace, frame.session_id,
                          str(frame.metadata.get("capture_source_id") or ""),
                          str(frame.metadata.get("capture_id") or frame.image.id), str(frame.timestamp_ms)))
    ref = "object:" + hashlib.sha256(identity.encode() + b"\0" + data).hexdigest()
    return FrameWrite(frame_id=ref, chunk_id="", session_id=frame.session_id,
                      ts_ms=frame.timestamp_ms, content_type=mime, data=data)


async def save_frames(frames, frame_store):
    unique = {frame.frame_id: frame for frame in frames}
    if not unique:
        return
    if frame_store is None:
        raise RuntimeError("frame store unavailable")
    batch, size = [], 0
    async def upload(values):
        refs = await frame_store.put_many(values)
        if refs != [frame.frame_id for frame in values]:
            raise RuntimeError("frame store did not confirm the original images")
    for frame in unique.values():
        if batch and size + len(frame.data) > 8 * 1024 * 1024:
            await upload(batch)
            batch, size = [], 0
        batch.append(frame)
        size += len(frame.data)
    if batch:
        await upload(batch)


async def save_frame(frame, frame_store, namespace: str) -> str:
    prepared = prepare_frame(frame, namespace)
    await save_frames([prepared], frame_store)
    return prepared.frame_id


def build_record(record_id, fields, *, snapshot=None, frame=None, image_ref=None, max_age_ms=2000):
    kind = fields.get("source_kind", "visual")
    source = {"kind": kind, "session_id": snapshot.session_id if snapshot else frame.session_id,
              "source_id": str(frame.metadata.get("capture_source_id") or "") if frame else "",
              "frame_id": str(frame.metadata.get("capture_id") or frame.image.id) if frame else "",
              "input_id": snapshot.source_input_id if snapshot else "",
              "input_text": snapshot.input_text if snapshot else ""}
    owner = fields.get("owner_subject_id")
    owner_name = fields.get("owner_name")
    if owner or owner_name:
        if snapshot is None:
            raise ValueError("ownership requires user context")
        source["ownership"] = {"input_id": snapshot.source_input_id, "input_text": snapshot.input_text,
                               "timestamp_ms": snapshot.source_timestamp_ms}
    if frame is not None:
        location = capture_location(frame, max_age_ms)
        if location:
            source["capture_location"] = location
    record = ObjectMemoryRecord.parse({"id": record_id, "category": fields["category"],
        "description": fields["description"], "location_text": fields.get("location_text"),
        "image_refs": [image_ref] if image_ref else [], "owner_subject_id": owner, "owner_name": owner_name,
        "timestamp_ms": frame.timestamp_ms if kind == "visual" else snapshot.source_timestamp_ms,
        "source": source})
    if snapshot and frame and snapshot.source_timestamp_ms > record.timestamp_ms:
        from dataclasses import replace
        record = replace(record, timestamp_ms=snapshot.source_timestamp_ms)
    return record
