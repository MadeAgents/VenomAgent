# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Capture-time binding from adapter fields or its recorded SLAM report."""
from __future__ import annotations

from copy import deepcopy
import json
import logging
import math
import re
import time
from typing import Any

from main_agent.memory.objects.config import ObjectMemoryConfig


logger = logging.getLogger(__name__)
_DIAGNOSTIC_INTERVAL_SEC = 30.0


class NavigationContextBuffer:
    def __init__(self, config: ObjectMemoryConfig, source_id: str):
        self.config = config
        self.source_id = source_id
        self._samples: list[dict] = []
        self._diagnostic_times: dict[tuple[str, str], float] = {}

    def offer(self, raw: dict[str, Any] | str, *, source_ts_ms: int = 0) -> None:
        # Shared capture location also supports person sightings when object memory is off.
        report_text = str(raw.get("summary") or "") if isinstance(raw, dict) else str(raw or "")
        raw = raw if isinstance(raw, dict) else {}
        sample = {}
        report_fallback_used = False
        fields = self.config.navigation_fields
        if not fields and isinstance(raw.get("slam_pose"), dict):
            # Native robot adapter fields. Never parse LLM prose or navigation goals.
            # Current adapters nest coordinates in position; older ones send x/y directly.
            # Select one coordinate group so incomplete nested poses cannot mix with old fields.
            position_path = "slam_pose.position" if isinstance(raw["slam_pose"].get("position"), dict) else "slam_pose"
            fields = {"observer_pose.x_m": f"{position_path}.x", "observer_pose.y_m": f"{position_path}.y",
                      "observer_pose.z_m": f"{position_path}.z",
                      "observer_pose.yaw_rad": "slam_pose.yaw_rad", "valid": "slam_pose.available",
                      "nav_sample_ts_ms": "slam_pose.timestamp_ms", "map_id": "slam_pose.map_id",
                      "coordinate_frame": "slam_pose.coordinate_frame"}
        for field, path in fields.items():
            value: Any = raw
            for part in path.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if value is not None:
                sample[field] = deepcopy(value)
        if not self.config.navigation_fields and sample:
            native = raw["slam_pose"]
            if not sample.get("map_id") and isinstance(native.get("map_name"), str):
                sample["map_id"] = native["map_name"]
            if sample.get("map_id") and not sample.get("coordinate_frame"):
                sample["coordinate_frame"] = sample["map_id"]
        if not self.config.navigation_fields:
            # Use the selected adapter's report at ingress, never a later LLM prompt.
            match = re.search(r"SLAM\s*位姿\s*x=([+-]?\d+(?:\.\d+)?),\s*y=([+-]?\d+(?:\.\d+)?),\s*朝向\s*([+-]?\d+(?:\.\d+)?)°(?:\s*\(地图\s+([^()]+)\))?", report_text)
            if not sample and match:
                report_fallback_used = True
                sample = {"observer_pose.x_m": float(match[1]), "observer_pose.y_m": float(match[2]),
                          "observer_pose.yaw_deg": float(match[3]), "valid": True}
                if match[4]:
                    sample.update(map_id=match[4].strip(), coordinate_frame=match[4].strip())
            if "SLAM 位姿 不可用" in report_text and not sample:
                sample = {"valid": False}
            if sample and not sample.get("nav_sample_ts_ms") and source_ts_ms > 0:
                sample.update(nav_sample_ts_ms=source_ts_ms, timestamp_kind="adapter_report")
            if sample and report_text:
                sample["pose_report_text"] = match[0] if match else "SLAM 位姿 不可用" if "SLAM 位姿 不可用" in report_text else ""
        for field, mapping in self.config.navigation_values.items():
            if field in sample:
                sample[field] = mapping.get(str(sample[field]), sample[field])
        pose = dict(sample.get("observer_pose") or {}) if isinstance(sample.get("observer_pose", {}), dict) else {}
        for key in ("x_m", "y_m", "z_m", "yaw_rad"):
            if "observer_pose." + key in sample:
                pose[key] = sample.pop("observer_pose." + key)
        degrees = sample.pop("observer_pose.yaw_deg", None)
        if _finite_number(degrees):
            pose["yaw_rad"] = math.radians(degrees)
        if pose:
            sample["observer_pose"] = pose
        diagnostic = {
            "source_ts_ms": source_ts_ms,
            "raw_slam_pose": deepcopy(raw.get("slam_pose")),
            "raw_slam_pose_type": type(raw.get("slam_pose")).__name__,
            "navigation_fields": dict(fields),
            "report_fallback_used": report_fallback_used,
            "pose_report_text": sample.get("pose_report_text", ""),
            "parsed_pose": deepcopy(sample.get("observer_pose")),
            "pose_field_types": {k: type(pose.get(k)).__name__ for k in ("x_m", "y_m", "yaw_rad")},
            "pose_field_valid": {k: _finite_number(pose.get(k)) for k in ("x_m", "y_m")},
            "adapter_valid": sample.get("valid"),
            "nav_sample_ts_ms": sample.get("nav_sample_ts_ms"),
            "nav_sample_ts_type": type(sample.get("nav_sample_ts_ms")).__name__,
        }
        timestamp = sample.get("nav_sample_ts_ms")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp) or timestamp <= 0):
            self._log_failure("offer", "navigation_timestamp_invalid", diagnostic)
            return
        sample["nav_sample_ts_ms"] = int(timestamp)
        # Keep raw diagnostics with their own sample; never expose them as location evidence.
        sample["_diagnostic"] = diagnostic
        # Replace a repeated source sample without assigning a new receive time.
        self._samples = [s for s in self._samples if s["nav_sample_ts_ms"] != int(timestamp)]
        self._samples.append(sample)
        self._samples.sort(key=lambda s: s["nav_sample_ts_ms"])
        self._samples = self._samples[-32:]

    def snapshot(self, timestamp_ms: int) -> dict:
        cfg = self.config
        samples = [s for s in self._samples if s["nav_sample_ts_ms"] <= timestamp_ms]
        if not samples:
            self._log_failure("snapshot", "location_missing", {
                "frame_timestamp_ms": timestamp_ms,
                "buffered_samples": len(self._samples),
                "latest_sample_ts_ms": self._samples[-1]["nav_sample_ts_ms"] if self._samples else None,
            })
            return {"valid": False, "reason": "location_missing", "source_id": self.source_id}
        sample = deepcopy(samples[-1])
        diagnostic = sample.pop("_diagnostic", {})
        sample.update(source_id=self.source_id, source="test_fixture" if cfg.test_mode else "navigation_adapter")
        # A deployment map may supply missing map identity, but a reported mismatch is never replaced.
        sample["timestamp_kind"] = sample.get("timestamp_kind", "navigation_sample")
        sample["map_id_source"] = "adapter" if "map_id" in sample else "deployment_config"
        sample.setdefault("environment_id", cfg.environment_id)
        sample.setdefault("map_id", cfg.map_id)
        sample["image_ts_ms"] = timestamp_ms
        sample["frame_timestamp_ms"] = timestamp_ms
        sample["pose_timestamp_ms"] = sample["nav_sample_ts_ms"]
        reason = ""
        poi = cfg.pois.get(str(sample.get("poi_id") or ""))
        pose = sample.get("observer_pose")
        numeric_pose = isinstance(pose, dict) and all(_finite_number(pose.get(k)) for k in ("x_m", "y_m"))
        effective_map = cfg.map_id or str(sample.get("map_id") or "")
        pose_valid = (bool(effective_map) and sample.get("coordinate_frame") == effective_map
                      and isinstance(pose, dict)
                      and all(_finite_number(pose.get(key)) for key in ("x_m", "y_m")))
        if pose_valid:
            # Adapter coordinates use metres; explicitly supplied degrees were
            # converted above. Unknown optional values remain absent.
            sample["observer_pose"] = {key: pose[key] for key in ("x_m", "y_m", "z_m", "yaw_rad")
                                       if _finite_number(pose.get(key))}
            sample["position_semantics"] = "robot_observation_pose"
            if "yaw_rad" in sample["observer_pose"]:
                sample["heading_semantics"] = "robot_map_yaw_rad"
        elif not effective_map and numeric_pose:
            # Retain measured capture coordinates without claiming a mapped location.
            sample["observer_pose"] = {k: pose[k] for k in ("x_m", "y_m", "z_m", "yaw_rad") if _finite_number(pose.get(k))}
            sample["position_semantics"] = "robot_observation_pose"
        else:
            sample.pop("observer_pose", None)
        if self.source_id not in ({cfg.source_id, *cfg.allowed_sources} - {""}):
            reason = "wrong_source"
        elif not cfg.environment_id or sample.get("environment_id") != cfg.environment_id or cfg.map_id and sample.get("map_id") != cfg.map_id:
            reason = "wrong_map"
        elif timestamp_ms - sample["nav_sample_ts_ms"] > cfg.location_max_age_ms:
            reason = "location_stale"
        elif sample.get("valid") is not True:
            reason = "location_invalid"
        elif not effective_map:
            reason = "map_unconfigured"
        elif not pose_valid:
            # Retain older explicit POI-only adapters and fixture recordings.
            # A new positive observation with a real pose needs none of these
            # arrival/zone constraints; those still matter for negative coverage.
            if pose is not None:
                reason = "pose_invalid_or_wrong_frame"
            elif not poi or not poi.get("goal_ref"):
                reason = "pose_missing"
            elif sample.get("navigation_state") != "arrived" or sample.get("motion_state") != "stationary":
                reason = "moving_or_not_arrived"
            elif sample.get("observation_zone_id") not in (poi.get("zones") or {}):
                reason = "observation_zone_unknown"
        if poi:
            sample.update(poi_name=poi.get("name", sample["poi_id"]), poi_goal_ref=poi.get("goal_ref"))
            sample["zone_description"] = (poi.get("zones") or {}).get(sample.get("observation_zone_id"), "")
        # Pose admission alone never means the camera inspected a whole region.
        # Keep an explicit coverage flag only for an audited stationary zone.
        sample["coverage_complete"] = bool(not reason and sample.get("coverage_complete") is True
            and sample.get("navigation_state") == "arrived"
            and sample.get("motion_state") == "stationary" and poi
            and sample.get("observation_zone_id") in (poi.get("zones") or {}))
        sample["pose_valid"] = bool(numeric_pose and reason in {"", "map_unconfigured"})
        if not reason and pose_valid:
            landmarks = []
            from main_agent.memory.objects.map import observation_landmarks
            for key, point in observation_landmarks(effective_map, cfg.pois).items():
                anchor = point.get("observer_pose") or {}
                if point.get("map_id") != effective_map or not all(_finite_number(anchor.get(k)) for k in ("x_m", "y_m")):
                    continue
                distance = math.hypot(pose["x_m"]-anchor["x_m"], pose["y_m"]-anchor["y_m"])
                landmarks.append((distance, key, point))
            if landmarks:
                distance, key, point = min(landmarks, key=lambda x: x[0])
                sample["nearby_landmark"] = {"distance_m": round(distance, 1), "nearby": distance <= cfg.nearby_radius_m, "name": point.get("name", key), "scene": point.get("scene", ""), "region": point.get("region", "")}
        sample["valid"] = not reason
        sample["reason"] = reason
        if reason:
            self._log_failure("snapshot", reason, {
                **diagnostic,
                "frame_timestamp_ms": timestamp_ms,
                "pose_age_ms": timestamp_ms - sample["nav_sample_ts_ms"],
                "location_max_age_ms": cfg.location_max_age_ms,
                "map_id": sample.get("map_id"),
                "configured_map_id": cfg.map_id,
                "coordinate_frame": sample.get("coordinate_frame"),
                "environment_id": sample.get("environment_id"),
                "configured_environment_id": cfg.environment_id,
                "coordinate_frame_matches": sample.get("coordinate_frame") == effective_map,
            })
        return sample

    def _log_failure(self, stage: str, reason: str, details: dict) -> None:
        """Rate-limit each failure per source; logging cannot interrupt capture."""
        key = (stage, reason)
        now = time.monotonic()
        previous = self._diagnostic_times.get(key)
        if previous is not None and now - previous < _DIAGNOSTIC_INTERVAL_SEC:
            return
        self._diagnostic_times[key] = now
        payload = {"source_id": self.source_id, "stage": stage, "reason": reason, **details}
        try:
            logger.warning("location_validation_failed %s", json.dumps(payload, ensure_ascii=False, default=str))
        except Exception:
            pass
        try:
            from utils.observer import emit_event

            emit_event("perception", "location_validation_failed", payload)
        except Exception:
            pass


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
