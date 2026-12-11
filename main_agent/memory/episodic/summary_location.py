# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Map evidence from the sealed summary segment, for the profiles in ``map.summary_embodiments``."""
from __future__ import annotations

import logging
import math

from config import embodiment_id
from config.map_assets import load_map, summary_embodiments
from main_agent.brain.floorplan import SlamPose, floorplan_map_id, map_anchors, render_floorplan_at_pose
from main_agent.memory.objects.config import load_object_config
from main_agent.memory.people.observations import observation_location
from main_agent.memory.models import format_time_millis_text

logger = logging.getLogger(__name__)


def summary_location_enabled() -> bool:
    return embodiment_id() in summary_embodiments() and load_map() is not None


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def summary_location_content(segment) -> list[dict]:
    """Use at most the first and last valid frame poses; report an unlocated tail.

    Both runtime timelines carry capture-time location_context. No live body
    state, navigation target or earlier segment is used to fill missing poses.
    """
    if not summary_location_enabled():
        return []
    frames = []
    for event in segment.events:
        if event.kind not in {"frame", "visual_frame"} or event.session_id != segment.session_id:
            continue
        data = _get(event, "data", None) or _get(event, "payload", {})
        timestamp = int(_get(data.get("frame"), "source_ts", 0) or 0)
        if not timestamp or not segment.start_ms <= timestamp <= segment.end_ms:
            continue
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else data
        frames.append((timestamp, metadata))
    if not frames:
        return []
    frames.sort(key=lambda item: item[0])
    max_age_ms = load_object_config().location_max_age_ms
    located = []
    for timestamp, metadata in frames:
        location = observation_location(
            metadata.get("location_context") or {}, timestamp_ms=timestamp,
            source_id=str(metadata.get("capture_source_id") or ""), max_age_ms=max_age_ms,
        )
        pose = location.get("observer_pose") or {}
        if location.get("status") != "valid" or location.get("map_id") != floorplan_map_id() or "yaw_rad" not in pose:
            continue
        located.append((timestamp, location))
    selected = located[:1] + (located[-1:] if len(located) > 1 and located[-1][0] != located[0][0] else [])
    content = []
    rendered_times = []
    for timestamp, location in selected:
        pose = location["observer_pose"]
        try:
            drawing = render_floorplan_at_pose(
                SlamPose(pose["x_m"], pose["y_m"], math.degrees(pose["yaw_rad"])),
                map_id=location["map_id"], timestamp_ms=timestamp,
            )
        except (OSError, ValueError):
            logger.warning("Summary floorplan unavailable", exc_info=True)
            continue
        if drawing is None:
            continue
        if not rendered_times:
            content.append({"type": "text", "text": (
                "## 当前片段地图定位\n" + load_map().summary_legend
            )})
        rendered_times.append(timestamp)
        nearby = sorted(
            ((math.hypot(anchor.x - drawing.pose.x, anchor.y - drawing.pose.y), anchor.name)
             for anchor in map_anchors()),
        )[:3]
        landmarks = "、".join(f"{name}（{distance:.2f} 米）" for distance, name in nearby)
        content.extend([
            {"type": "text", "text": (
                f"地图：{location['map_id']}\n"
                f"对应画面时间：{format_time_millis_text(timestamp)}；"
                f"定位采样时间：{format_time_millis_text(location['pose_timestamp_ms'])}\n"
                f"当时位姿：x={drawing.pose.x:.2f}, y={drawing.pose.y:.2f}, 朝向 {drawing.pose.yaw_deg:.1f}°。\n"
                + (f"最近图上地标（直线距离，不代表可达路线）：{landmarks}。" if landmarks else "")
            )},
            {"type": "image_url", "kind": "floorplan", "image_url": {"url": drawing.data_url()}},
        ])
    if not rendered_times:
        content.append({"type": "text", "text":
            "## 当前片段地图定位\n本段没有可用的地图定位图；仅根据画面描述环境，不推断地图位置或朝向。"})
    elif rendered_times[-1] < frames[-1][0]:
        content.append({"type": "text", "text":
            "地图只代表所标时刻的最后确认位置；本段后续画面无可用地图定位，不能据此确认片段末仍在原处。"})
    return content
