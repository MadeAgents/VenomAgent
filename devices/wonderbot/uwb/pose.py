# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Fuse phone IMU heading with UWB range. Tag is treated as world origin."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import UWB_STALE_MS, UwbFix, wrap_deg

IMU_STALE_MS = 500
WORLD_FRAME = "world"


@dataclass(frozen=True, slots=True)
class ImuSample:
    sample_ts_ms: int
    yaw_deg: float
    alpha: float | None = None
    beta: float | None = None
    gamma: float | None = None
    absolute: bool = False


@dataclass(frozen=True, slots=True)
class RobotPose:
    sample_ts_ms: int
    frame_id: str
    valid: bool
    yaw_deg: float | None
    xy_valid: bool
    source: str
    x_m: float | None = None
    y_m: float | None = None
    z_m: float | None = None
    distance_m: float | None = None
    confidence: float = 0.0

    def as_brain_dict(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "yaw_deg": self.yaw_deg,
            "xy_valid": self.xy_valid,
            "source": self.source,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "z_m": self.z_m,
            "distance_m": self.distance_m,
            "confidence": self.confidence,
            "frame_id": self.frame_id,
            "sample_ts_ms": self.sample_ts_ms,
        }

    def as_text(self) -> str:
        if self.source == "none":
            return "位姿无效"
        yaw = "航向未知" if self.yaw_deg is None else f"航向{self.yaw_deg:.1f}°"
        if self.xy_valid and self.x_m is not None and self.y_m is not None:
            where = f"x={self.x_m:.2f}m y={self.y_m:.2f}m"
        elif self.distance_m is not None:
            where = f"距标签{self.distance_m:.2f}m"
        else:
            where = "位置未知"
        return f"位姿 {yaw}，{where} ({self.source})"


def imu_from_message(message: dict) -> ImuSample | None:
    payload = message.get("payload")
    if not isinstance(payload, dict):
        return None
    orientation = payload.get("orientation_deg")
    if not isinstance(orientation, dict):
        return None
    compass = orientation.get("compass_heading_deg")
    alpha = orientation.get("alpha")
    yaw = compass if isinstance(compass, (int, float)) and not isinstance(compass, bool) else alpha
    if not isinstance(yaw, (int, float)) or isinstance(yaw, bool):
        return None
    sample_ts = message.get("sample_ts_ms")
    if not isinstance(sample_ts, (int, float)) or isinstance(sample_ts, bool):
        return None
    return ImuSample(
        sample_ts_ms=int(sample_ts),
        yaw_deg=wrap_deg(float(yaw)),
        alpha=float(alpha) if isinstance(alpha, (int, float)) and not isinstance(alpha, bool) else None,
        beta=_optional_float(orientation.get("beta")),
        gamma=_optional_float(orientation.get("gamma")),
        absolute=bool(orientation.get("absolute")),
    )


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def fuse_pose(
    *,
    uwb: UwbFix | None,
    imu: ImuSample | None,
    now_ms: int,
    uwb_stale_ms: int = UWB_STALE_MS,
    imu_stale_ms: int = IMU_STALE_MS,
) -> RobotPose:
    """Yaw from phone IMU; range from UWB on the car center.

    When both are fresh the tag is origin and the car pose is
    ``-R(yaw) * tag_in_robot``. UWB AOA only locates the tag in the robot
    frame; it does not replace IMU heading.
    """

    imu_fresh = _fresh(imu.sample_ts_ms if imu else None, now_ms, imu_stale_ms)
    uwb_fresh = (
        uwb is not None
        and uwb.available
        and _fresh(uwb.sample_ts_ms, now_ms, uwb_stale_ms)
    )
    yaw = float(imu.yaw_deg) if imu_fresh and imu is not None else None
    if yaw is not None:
        yaw = wrap_deg(yaw)
    distance = float(uwb.distance_m) if uwb_fresh and uwb is not None else None
    sample_ts = now_ms
    if imu_fresh and uwb_fresh and imu is not None and uwb is not None:
        x_m, y_m = _robot_in_tag_frame(uwb.x_m, uwb.y_m, yaw or 0.0)
        return RobotPose(
            sample_ts_ms=max(imu.sample_ts_ms, uwb.sample_ts_ms),
            frame_id=WORLD_FRAME,
            valid=True,
            yaw_deg=yaw,
            xy_valid=True,
            source="uwb+imu",
            x_m=x_m,
            y_m=y_m,
            z_m=0.0,
            distance_m=distance,
            confidence=min(1.0, max(0.0, uwb.quality / 100.0)),
        )
    if uwb_fresh and uwb is not None:
        return RobotPose(
            sample_ts_ms=uwb.sample_ts_ms,
            frame_id=WORLD_FRAME,
            valid=False,
            yaw_deg=None,
            xy_valid=False,
            source="uwb",
            x_m=None,
            y_m=None,
            z_m=None,
            distance_m=distance,
            confidence=min(1.0, max(0.0, uwb.quality / 100.0)),
        )
    if imu_fresh and imu is not None:
        return RobotPose(
            sample_ts_ms=imu.sample_ts_ms,
            frame_id=WORLD_FRAME,
            valid=True,
            yaw_deg=yaw,
            xy_valid=False,
            source="imu",
            distance_m=None,
            confidence=1.0,
        )
    return RobotPose(
        sample_ts_ms=sample_ts,
        frame_id=WORLD_FRAME,
        valid=False,
        yaw_deg=None,
        xy_valid=False,
        source="none",
    )


def _robot_in_tag_frame(tag_x: float, tag_y: float, yaw_deg: float) -> tuple[float, float]:
    yaw = math.radians(yaw_deg)
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    world_tag_x = cos_y * tag_x - sin_y * tag_y
    world_tag_y = sin_y * tag_x + cos_y * tag_y
    return -world_tag_x, -world_tag_y


def _fresh(sample_ts_ms: int | None, now_ms: int, stale_ms: int) -> bool:
    if sample_ts_ms is None:
        return False
    return 0 <= int(now_ms) - int(sample_ts_ms) <= int(stale_ms)


@dataclass(frozen=True, slots=True)
class HitMemory:
    sample_ts_ms: int
    reason: str
    x_m: float | None = None
    y_m: float | None = None
    yaw_deg: float | None = None
    distance_m: float | None = None
    xy_valid: bool = False
    safe_x_m: float | None = None
    safe_y_m: float | None = None
    safe_yaw_deg: float | None = None
    safe_xy_valid: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "reason": self.reason,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "yaw_deg": self.yaw_deg,
            "distance_m": self.distance_m,
            "xy_valid": self.xy_valid,
            "safe_x_m": self.safe_x_m,
            "safe_y_m": self.safe_y_m,
            "safe_yaw_deg": self.safe_yaw_deg,
            "safe_xy_valid": self.safe_xy_valid,
            "sample_ts_ms": self.sample_ts_ms,
        }

    def as_text(self) -> str:
        where = "位置未知"
        if self.xy_valid and self.x_m is not None and self.y_m is not None:
            where = f"x={self.x_m:.2f}m y={self.y_m:.2f}m"
        yaw = "航向未知" if self.yaw_deg is None else f"航向{self.yaw_deg:.1f}°"
        return f"上次碰撞 {where}，{yaw}（{self.reason}）"


@dataclass(frozen=True, slots=True)
class ReturnPlan:
    reverse_m: float
    rotate_deg: float
    forward_m: float
    source: str
    goal_yaw_deg: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "reverse_m": round(self.reverse_m, 3),
            "rotate_deg": round(self.rotate_deg, 1),
            "forward_m": round(self.forward_m, 3),
            "goal_yaw_deg": None if self.goal_yaw_deg is None else round(self.goal_yaw_deg, 1),
            "source": self.source,
            "actions": self.actions(),
        }

    def actions(self) -> list[dict[str, object]]:
        steps: list[dict[str, object]] = []
        if self.reverse_m >= 0.08:
            steps.append({"action": "backward", "meters": round(self.reverse_m, 3)})
        if abs(self.rotate_deg) >= 4.0:
            side = "rotate_left" if self.rotate_deg > 0 else "rotate_right"
            steps.append({"action": side, "degrees": round(abs(self.rotate_deg), 1)})
        if self.forward_m >= 0.12:
            steps.append({"action": "forward", "meters": round(self.forward_m, 3)})
        return steps

    def as_text(self) -> str:
        turn = "不转"
        if abs(self.rotate_deg) >= 4.0:
            side = "左转" if self.rotate_deg > 0 else "右转"
            turn = f"{side}{abs(self.rotate_deg):.0f}°"
        return (
            f"规划动作 后退{self.reverse_m:.2f}m，{turn}，前进{self.forward_m:.2f}m"
        )


def plan_actions_to_xy(
    *,
    current_x: float,
    current_y: float,
    current_yaw: float | None,
    goal_x: float,
    goal_y: float,
    reverse_m: float = 0.0,
) -> ReturnPlan:
    """Compose reverse / rotate / forward from two planar poses."""

    dx = float(goal_x) - float(current_x)
    dy = float(goal_y) - float(current_y)
    forward_m = max(0.0, math.hypot(dx, dy))
    bearing = math.degrees(math.atan2(dy, dx))
    rotate_deg = 0.0 if current_yaw is None else wrap_deg(bearing - float(current_yaw))
    return ReturnPlan(
        reverse_m=max(0.0, float(reverse_m)),
        rotate_deg=rotate_deg,
        forward_m=min(forward_m, 2.0),
        source="xy",
        goal_yaw_deg=bearing,
    )


def plan_return_route(*, hit: HitMemory, current: RobotPose | None) -> ReturnPlan:
    """Geometric retreat: back off the contact, then drive toward last safe pose."""

    reverse_m = 0.25
    cur_x = current.x_m if current is not None and current.xy_valid else hit.x_m
    cur_y = current.y_m if current is not None and current.xy_valid else hit.y_m
    cur_yaw = current.yaw_deg if current is not None and current.yaw_deg is not None else hit.yaw_deg
    if hit.safe_xy_valid and hit.safe_x_m is not None and hit.safe_y_m is not None:
        if cur_x is not None and cur_y is not None:
            plan = plan_actions_to_xy(
                current_x=float(cur_x),
                current_y=float(cur_y),
                current_yaw=cur_yaw,
                goal_x=float(hit.safe_x_m),
                goal_y=float(hit.safe_y_m),
                reverse_m=reverse_m,
            )
            return ReturnPlan(
                reverse_m=plan.reverse_m,
                rotate_deg=plan.rotate_deg,
                forward_m=max(0.15, plan.forward_m),
                source="safe_pose",
                goal_yaw_deg=plan.goal_yaw_deg,
            )
    return ReturnPlan(
        reverse_m=0.30,
        rotate_deg=180.0,
        forward_m=0.40,
        source="yaw_escape",
        goal_yaw_deg=None if cur_yaw is None else wrap_deg(float(cur_yaw) + 180.0),
    )


def compact_pose(pose: RobotPose | None) -> dict[str, object]:
    if pose is None:
        return {"valid": False, "source": "none"}
    return pose.as_brain_dict()


def measure_pose_delta(
    before: RobotPose,
    after: RobotPose,
) -> tuple[float | None, float | None, float | None, float | None]:
    dx = dy = None
    if before.xy_valid and after.xy_valid and before.x_m is not None and after.x_m is not None:
        if before.y_m is not None and after.y_m is not None:
            dx = float(after.x_m) - float(before.x_m)
            dy = float(after.y_m) - float(before.y_m)
    dyaw = None
    if before.yaw_deg is not None and after.yaw_deg is not None:
        dyaw = wrap_deg(float(after.yaw_deg) - float(before.yaw_deg))
    moved = None
    if dx is not None and dy is not None:
        moved = math.hypot(dx, dy)
    return dx, dy, dyaw, moved


@dataclass(frozen=True, slots=True)
class ActionTrace:
    trace_id: str
    action: str
    tool: str
    start_ms: int
    end_ms: int
    before: dict[str, object]
    after: dict[str, object]
    dx_m: float | None = None
    dy_m: float | None = None
    dyaw_deg: float | None = None
    moved_m: float | None = None
    obstacle_stopped: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "trace_id": self.trace_id,
            "action": self.action,
            "tool": self.tool,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "before": dict(self.before),
            "after": dict(self.after),
            "dx_m": self.dx_m,
            "dy_m": self.dy_m,
            "dyaw_deg": self.dyaw_deg,
            "moved_m": self.moved_m,
            "obstacle_stopped": self.obstacle_stopped,
        }

    def as_text(self) -> str:
        start = _pose_short(self.before)
        end = _pose_short(self.after)
        bits = [f"{self.action} {start} → {end}"]
        if self.moved_m is not None:
            bits.append(f"平移{self.moved_m:.2f}m")
        if self.dyaw_deg is not None:
            bits.append(f"转向{self.dyaw_deg:+.1f}°")
        if self.obstacle_stopped:
            bits.append("碰到障碍停下")
        return "，".join(bits)


def make_action_trace(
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
    from uuid import uuid4

    dx, dy, dyaw, moved = measure_pose_delta(before, after)
    started = int(start_ms if start_ms is not None else before.sample_ts_ms)
    ended = int(end_ms if end_ms is not None else after.sample_ts_ms)
    suffix = str(call_id or uuid4().hex)[:8]
    return ActionTrace(
        trace_id=f"wb_{ended}_{suffix}",
        action=str(action),
        tool=str(tool),
        start_ms=started,
        end_ms=ended,
        before=compact_pose(before),
        after=compact_pose(after),
        dx_m=None if dx is None else round(dx, 3),
        dy_m=None if dy is None else round(dy, 3),
        dyaw_deg=None if dyaw is None else round(dyaw, 1),
        moved_m=None if moved is None else round(moved, 3),
        obstacle_stopped=bool(obstacle_stopped),
    )


def format_pose_chunk_summary(tool: str, traces: list[ActionTrace]) -> str:
    if not traces:
        return ""
    lines = [f"空间轨迹（{tool}，{len(traces)}步）"]
    for index, trace in enumerate(traces, start=1):
        lines.append(f"{index}. {trace.as_text()}")
    first = traces[0]
    last = traces[-1]
    before = RobotPose(
        sample_ts_ms=int(first.start_ms),
        frame_id="world",
        valid=bool(first.before.get("valid")),
        yaw_deg=_optional_float(first.before.get("yaw_deg")),
        xy_valid=bool(first.before.get("xy_valid")),
        source=str(first.before.get("source") or "none"),
        x_m=_optional_float(first.before.get("x_m")),
        y_m=_optional_float(first.before.get("y_m")),
        distance_m=_optional_float(first.before.get("distance_m")),
    )
    after = RobotPose(
        sample_ts_ms=int(last.end_ms),
        frame_id="world",
        valid=bool(last.after.get("valid")),
        yaw_deg=_optional_float(last.after.get("yaw_deg")),
        xy_valid=bool(last.after.get("xy_valid")),
        source=str(last.after.get("source") or "none"),
        x_m=_optional_float(last.after.get("x_m")),
        y_m=_optional_float(last.after.get("y_m")),
        distance_m=_optional_float(last.after.get("distance_m")),
    )
    dx, dy, dyaw, moved = measure_pose_delta(before, after)
    net = []
    if moved is not None:
        net.append(f"净平移{moved:.2f}m")
    if dyaw is not None:
        net.append(f"净转向{dyaw:+.1f}°")
    if net:
        lines.append("合计 " + "，".join(net))
    return "\n".join(lines)


def build_pose_chunk_payload(
    traces: list[ActionTrace],
    *,
    tool: str,
    session_id: str = "",
) -> dict[str, object]:
    summary = format_pose_chunk_summary(tool, traces)
    start_ms = traces[0].start_ms
    end_ms = traces[-1].end_ms
    return {
        "chunk_id": str(traces[-1].trace_id),
        "timestamp_ms": end_ms,
        "session_id": session_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "summary_source": "brain",
        "summary": summary,
        "refs": {
            "kind": "wonderbot_pose_trace",
            "tool": tool,
            "traces": [trace.as_dict() for trace in traces],
        },
    }


def _pose_short(payload: dict[str, object]) -> str:
    yaw = payload.get("yaw_deg")
    heading = "航向未知" if not isinstance(yaw, (int, float)) or isinstance(yaw, bool) else f"航向{float(yaw):.1f}°"
    if payload.get("xy_valid") and _optional_float(payload.get("x_m")) is not None:
        return f"{heading} x={float(payload['x_m']):.2f}m y={float(payload['y_m']):.2f}m"
    distance = _optional_float(payload.get("distance_m"))
    if distance is not None:
        return f"{heading} 距标签{distance:.2f}m"
    return heading
