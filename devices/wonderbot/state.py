# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Small, agent-safe representation of the WonderBot body state."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from typing import Any

from .protocol import DIR_STOP, DistanceVoltage
from .uwb.geometry import UWB_STALE_MS, UwbFix, render_uwb_text
from .uwb.pose import (
    IMU_STALE_MS,
    ActionTrace,
    HitMemory,
    ImuSample,
    RobotPose,
    fuse_pose,
    make_action_trace,
    plan_return_route,
)

SERVO_MIN_ANGLE = 0
SERVO_MAX_ANGLE = 100
SERVO_STEP_DEG = 15


@dataclass
class WonderBotState:
    connected: bool = False
    direction: int = DIR_STOP
    speed: int = 100
    servo_angle: int = 90
    avoidance_enabled: bool = False
    distance: int | None = None
    voltage_mv: int | None = None
    updated_at_ms: int | None = None
    status_max_age_sec: float = 5.0
    soft_stop_distance_mm: int = 200
    # Readings older than this are ignored by the software front-stop.
    soft_stop_max_age_sec: float = 1.0
    ble_error: str | None = None
    uwb: UwbFix | None = None
    uwb_stale_ms: int = UWB_STALE_MS
    imu: ImuSample | None = None
    imu_stale_ms: int = IMU_STALE_MS
    pose: RobotPose | None = None
    last_safe: RobotPose | None = None
    last_hit: HitMemory | None = None
    action_traces: deque[ActionTrace] = field(default_factory=lambda: deque(maxlen=64))

    def note_connected(self) -> None:
        self.connected = True
        self.ble_error = None

    def note_disconnect(self, message: str) -> None:
        self.connected = False
        self.ble_error = message

    def update_uplink(self, report: DistanceVoltage | int) -> None:
        if isinstance(report, DistanceVoltage):
            self.distance = report.distance
            self.voltage_mv = report.voltage_mv
        else:
            self.speed = report
        self.updated_at_ms = int(time.time() * 1000)

    def note_uwb(self, sample: UwbFix) -> None:
        self.uwb = sample
        self._refresh_pose()

    def note_imu(self, sample: ImuSample) -> None:
        self.imu = sample
        self._refresh_pose()

    def _refresh_pose(self, now_ms: int | None = None) -> RobotPose:
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        pose = fuse_pose(
            uwb=self.uwb,
            imu=self.imu,
            now_ms=now,
            uwb_stale_ms=self.uwb_stale_ms,
            imu_stale_ms=self.imu_stale_ms,
        )
        self.pose = pose
        return pose

    def pose_snapshot(self, now_ms: int | None = None) -> RobotPose:
        return self._refresh_pose(now_ms)

    def mark_safe_pose(self, now_ms: int | None = None) -> RobotPose:
        pose = self.pose_snapshot(now_ms)
        if pose.source != "none":
            self.last_safe = pose
        return pose

    def note_hit(self, reason: str, now_ms: int | None = None) -> HitMemory:
        pose = self.pose_snapshot(now_ms)
        safe = self.last_safe
        memory = HitMemory(
            sample_ts_ms=pose.sample_ts_ms,
            reason=reason,
            x_m=pose.x_m,
            y_m=pose.y_m,
            yaw_deg=pose.yaw_deg,
            distance_m=pose.distance_m,
            xy_valid=pose.xy_valid,
            safe_x_m=None if safe is None else safe.x_m,
            safe_y_m=None if safe is None else safe.y_m,
            safe_yaw_deg=None if safe is None else safe.yaw_deg,
            safe_xy_valid=bool(safe is not None and safe.xy_valid),
        )
        self.last_hit = memory
        return memory

    def record_action(
        self,
        *,
        action: str,
        tool: str,
        before: RobotPose,
        after: RobotPose,
        call_id: str = "",
        obstacle_stopped: bool = False,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> ActionTrace:
        trace = make_action_trace(
            action=action,
            tool=tool,
            before=before,
            after=after,
            call_id=call_id,
            obstacle_stopped=obstacle_stopped,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        self.action_traces.append(trace)
        if obstacle_stopped and self.last_safe is None:
            self.last_safe = before
        return trace

    def drain_action_traces(self) -> list[ActionTrace]:
        traces = list(self.action_traces)
        self.action_traces.clear()
        return traces

    def return_plan(self, now_ms: int | None = None) -> dict[str, object] | None:
        if self.last_hit is None:
            return None
        plan = plan_return_route(hit=self.last_hit, current=self.pose_snapshot(now_ms))
        return plan.as_dict()

    def fresh_uwb(self, now_ms: int | None = None) -> UwbFix | None:
        sample = self.uwb
        if sample is None or not sample.available:
            return None
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        if now - sample.sample_ts_ms > int(self.uwb_stale_ms):
            return None
        return sample

    def describe(self) -> str:
        if self.connected:
            connection = "已连接"
        elif self.ble_error:
            connection = f"未连接；{self.ble_error}"
        else:
            connection = "未连接"
        motion = "停车" if self.direction == DIR_STOP else f"方向码{self.direction}"
        distance = self._ultrasonic_description()
        voltage = f"电池{self.voltage_mv}mV" if self.voltage_mv is not None else "电池未知"
        return (
            f"小车{connection}，{motion}，速度{self.speed}，{distance}，"
            f"{self.servo_window_text()}，急停{self.soft_stop_distance_mm}mm"
            f"{'，固件避障开' if self.avoidance_enabled else ''}；{voltage}；"
            f"{self._uwb_description()}；{self._pose_description()}"
            f"{self._hit_description()}{self._trace_description()}"
        )

    def _ultrasonic_description(self) -> str:
        if self.distance is None or self.updated_at_ms is None:
            return "超声波无读数"
        age_ms = int(time.time() * 1000) - self.updated_at_ms
        if age_ms > int(self.status_max_age_sec * 1_000):
            return f"超声波过期{self.distance}mm"
        return f"超声波{self.distance}mm"

    def _uwb_description(self) -> str:
        sample = self.fresh_uwb()
        return render_uwb_text(sample, stale=sample is None)

    def _pose_description(self) -> str:
        pose = self.pose_snapshot()
        return pose.as_text()

    def _hit_description(self) -> str:
        if self.last_hit is None:
            return ""
        plan = plan_return_route(hit=self.last_hit, current=self.pose_snapshot())
        return f"；{self.last_hit.as_text()}；{plan.as_text()}"

    def _trace_description(self) -> str:
        if not self.action_traces:
            return ""
        last = self.action_traces[-1]
        return f"；最近动作 {last.as_text()}"

    def front_obstacle_too_close(self) -> bool:
        return self.front_distance_at_or_below(self.soft_stop_distance_mm)

    def front_distance_at_or_below(self, threshold_mm: int) -> bool:
        if self.distance is None or self.updated_at_ms is None:
            return False
        if self.distance <= 0 or threshold_mm <= 0:
            return False
        age_ms = int(time.time() * 1000) - self.updated_at_ms
        if age_ms > int(min(self.status_max_age_sec, self.soft_stop_max_age_sec) * 1_000):
            return False
        return self.distance <= threshold_mm

    def fresh_front_distance(self) -> int | None:
        if self.distance is None or self.updated_at_ms is None or self.distance <= 0:
            return None
        age_ms = int(time.time() * 1000) - self.updated_at_ms
        if age_ms > int(min(self.status_max_age_sec, self.soft_stop_max_age_sec) * 1_000):
            return None
        return int(self.distance)

    def servo_window(self) -> dict[str, Any]:
        current = int(self.servo_angle)
        up_target = current + SERVO_STEP_DEG
        down_target = current - SERVO_STEP_DEG
        can_up = up_target <= SERVO_MAX_ANGLE
        can_down = down_target >= SERVO_MIN_ANGLE
        return {
            "servo_angle": current,
            "servo_min": SERVO_MIN_ANGLE,
            "servo_max": SERVO_MAX_ANGLE,
            "servo_step_deg": SERVO_STEP_DEG,
            "can_up": can_up,
            "can_down": can_down,
            "up_target": up_target if can_up else None,
            "down_target": down_target if can_down else None,
        }

    def servo_window_text(self) -> str:
        return f"俯仰{self.servo_window()['servo_angle']}"

    def snapshot(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "direction": self.direction,
            "speed": self.speed,
            "servo_angle": self.servo_angle,
            "avoidance_enabled": self.avoidance_enabled,
            "soft_stop_distance_mm": self.soft_stop_distance_mm,
            "distance": self.distance,
            "voltage_mv": self.voltage_mv,
            "updated_at_ms": self.updated_at_ms,
            "status_max_age_sec": self.status_max_age_sec,
            "ble_error": self.ble_error,
            "uwb": None if self.fresh_uwb() is None else self.uwb.as_body_dict(),
            "pose": self.pose_snapshot().as_brain_dict(),
            "last_hit": None if self.last_hit is None else self.last_hit.as_dict(),
            "return_plan": self.return_plan(),
            "action_traces": [trace.as_dict() for trace in self.action_traces],
            **self.servo_window(),
        }
