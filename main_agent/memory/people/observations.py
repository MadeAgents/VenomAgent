# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Code-owned, same-frame person sightings and their robot observation pose."""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def collect_person_observations(events, *, session_id: str) -> list[dict[str, Any]]:
    """Support both runtime timelines; never attach speech-time location to a face."""
    latest = {}
    for event in events:
        if event.kind not in {"frame", "visual_frame"} or event.session_id != session_id:
            continue
        data = _get(event, "data", None) or _get(event, "payload", {})
        frame = data.get("frame")
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else data
        timestamp = int(_get(frame, "source_ts", 0) or 0)
        if timestamp <= 0:
            continue
        for face in _get(frame, "faces", ()) or ():
            person_id = str(_get(face, "person_id", "") or "")
            store_id = str(_get(face, "identity_store_id", "") or "")
            if not person_id or not store_id or _get(face, "identity_status") != "confirmed":
                continue
            key = f"face:{store_id}:{person_id}"
            if key in latest and latest[key]["observed_at_ms"] >= timestamp:
                continue
            latest[key] = {
                "person_key": key,
                "observed_at_ms": timestamp,
                "location_context": deepcopy(metadata.get("location_context") or {}),
                "source": {
                    "session_id": session_id,
                    "frame_id": str(_get(frame, "image_uuid", "") or metadata.get("capture_id") or ""),
                    "source_id": str(metadata.get("capture_source_id") or ""),
                },
            }
    return list(latest.values())


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def observation_location(raw: dict, *, timestamp_ms: int, source_id: str,
                         max_age_ms: int = 2000) -> dict:
    """Accept only capture-validated location, preserving missing/stale status."""
    unknown = {"status": "unknown", "reason": str(raw.get("reason") or "location_missing")}
    if raw.get("valid") is not True:
        return unknown
    if not source_id or raw.get("source_id") != source_id:
        return {"status": "unknown", "reason": "wrong_source"}
    pose_ts = raw.get("pose_timestamp_ms") or raw.get("nav_sample_ts_ms")
    if not _number(pose_ts) or not 0 <= timestamp_ms - pose_ts <= max_age_ms:
        return {"status": "unknown", "reason": "location_stale"}
    frame_ts = raw.get("frame_timestamp_ms") or raw.get("image_ts_ms")
    if frame_ts != timestamp_ms:
        return {"status": "unknown", "reason": "frame_mismatch"}
    pose = raw.get("observer_pose") or {}
    map_id = str(raw.get("map_id") or "")
    if not map_id or raw.get("coordinate_frame") != map_id:
        return {"status": "unknown", "reason": "map_unconfigured_or_wrong_frame"}
    if not isinstance(pose, dict) or not all(_number(pose.get(k)) for k in ("x_m", "y_m")):
        return {"status": "unknown", "reason": "pose_missing"}
    location = {
        "status": "valid", "place": "", "map_id": map_id,
        "environment_id": str(raw.get("environment_id") or ""),
        "observer_pose": {k: pose[k] for k in ("x_m", "y_m", "z_m", "yaw_rad") if _number(pose.get(k))},
        "position_semantics": "robot_observation_pose",
        "pose_timestamp_ms": int(pose_ts),
    }
    landmark = raw.get("nearby_landmark") or {}
    if (isinstance(landmark, dict) and landmark.get("nearby") is True
            and landmark.get("name") and _number(landmark.get("distance_m"))
            and landmark["distance_m"] >= 0):
        location["place"] = str(landmark["name"])[:120] + "附近"
        location["nearby_landmark"] = {
            "name": str(landmark["name"])[:120], "distance_m": landmark["distance_m"],
        }
    return location


def render_last_seen_location(observation: dict) -> str:
    if not observation:
        return ""
    location = observation.get("location") or {}
    if location.get("status") != "valid":
        return "上次观察地点：未知"
    pose = location.get("observer_pose") or {}
    parts = [f"上次观察地点：{location.get('place') or '未命名位置'}",
             f"地图：{location.get('map_id', '')}",
             f"机器人坐标（米）：x={pose.get('x_m')}，y={pose.get('y_m')}"]
    if "yaw_rad" in pose:
        parts.append(f"机器人地图朝向：{pose['yaw_rad']} rad")
    parts.append("这是当时机器人的观察位置，可作为寻找起点；到达后需重新确认人物")
    return "；".join(parts)
