# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any, Awaitable, Callable

from devices.common.contracts import ControlDispatch, ResultSink, ToolCall, ToolResult

from .protocol import (
    DIR_BACKWARD,
    DIR_FORWARD,
    DIR_LEFT,
    DIR_LEFT_BACK,
    DIR_LEFT_FORWARD,
    DIR_RIGHT,
    DIR_RIGHT_BACK,
    DIR_RIGHT_FORWARD,
    DIR_ROTATE_LEFT,
    DIR_ROTATE_RIGHT,
    DIR_STOP,
    FRONT_APPROACH_DIRECTIONS,
    command_avoidance,
    command_motion,
    command_request_status,
    command_rgb,
    command_servo,
    command_speed,
)
from .state import SERVO_MAX_ANGLE, SERVO_MIN_ANGLE, SERVO_STEP_DEG, WonderBotState
from .transport import WonderBotBleTransport
from .uwb.geometry import wrap_deg

# Calibrated on the phone-camera image: the model's left is the vehicle's left.
# Rotate uses chassis yaw (DIR_ROTATE_LEFT/RIGHT). Lateral left/right are
# mirrored on the joystick map because the phone image is mirrored vs chassis.
_MOTION_DIRECTIONS = {
    "forward": DIR_FORWARD,
    "backward": DIR_BACKWARD,
    "left": DIR_RIGHT,
    "right": DIR_LEFT,
    "left_forward": DIR_RIGHT_FORWARD,
    "right_forward": DIR_LEFT_FORWARD,
    "left_back": DIR_RIGHT_BACK,
    "right_back": DIR_LEFT_BACK,
    "rotate_left": DIR_ROTATE_LEFT,
    "rotate_right": DIR_ROTATE_RIGHT,
    "stop": DIR_STOP,
}
_ROTATE_ACTIONS = frozenset({"rotate_left", "rotate_right"})
MINIMUM_MOTION_SPEED = 30
ROTATE_DURATION_MS = 250
MOVE_DURATION_MS = 500
MOTION_HOLD_INTERVAL_SEC = 0.15
MAX_PULSE_DURATION_MS = 800
MAX_YAW_HOLD_MS = 5000
_SERVO_DIRECTIONS = {
    "up": SERVO_STEP_DEG,
    "down": -SERVO_STEP_DEG,
}


class WonderBotControlHandler:
    def __init__(self, *, transport: WonderBotBleTransport, state: WonderBotState) -> None:
        self._transport = transport
        self._state = state
        self._result_sink: ResultSink | None = None
        self._closed = False
        self._busy = False
        self._exclusive_owner = ""
        self._exclusive_canceller: Callable[[], Awaitable[None]] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._pose_memory_sink: Callable[..., Awaitable[None] | None] | None = None

    def schedule(self, call: ToolCall) -> ControlDispatch:
        if self._closed:
            return ControlDispatch(status="failed", reason="wonderbot_control_closed")
        if self._exclusive_owner and call.name == "wonderbot_motion":
            task = asyncio.create_task(
                self._preempt_exclusive_then_motion(call),
                name=f"wonderbot-preempt-{call.call_id}",
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return ControlDispatch(status="accepted")
        if self._exclusive_owner:
            return ControlDispatch(
                status="failed",
                reason="wonderbot_skill_owns_control",
                details={"owner": self._exclusive_owner},
            )
        if self._busy:
            return ControlDispatch(status="failed", reason="wonderbot_busy")
        try:
            frames, details = self._build_commands(call)
        except ValueError as exc:
            details = {}
            if call.name == "wonderbot_servo":
                details = {
                    **self._state.servo_window(),
                    "hint": (
                        "支架仅用于上下俯仰，左右看请使用 rotate_left/rotate_right"
                    ),
                }
            return ControlDispatch(status="rejected", reason=str(exc), details=details)
        self._busy = True
        task = asyncio.create_task(
            self._execute(call, frames, details),
            name=f"wonderbot-tool-{call.call_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return ControlDispatch(status="accepted")

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def exclusive_owner(self) -> str:
        return self._exclusive_owner

    def claim(self, owner: str) -> bool:
        normalized = str(owner or "").strip()
        if not normalized or self._closed or self._busy or self._exclusive_owner:
            return False
        self._exclusive_owner = normalized
        return True

    def release(self, owner: str) -> None:
        if self._exclusive_owner == str(owner or "").strip():
            self._exclusive_owner = ""

    def set_exclusive_canceller(
        self,
        callback: Callable[[], Awaitable[None]] | None,
    ) -> None:
        self._exclusive_canceller = callback

    async def perform(
        self,
        call: ToolCall,
        *,
        owner: str = "",
    ) -> ToolResult:
        """Execute one SDK-internal step through the same BLE safety boundary."""

        normalized_owner = str(owner or "").strip()
        if self._closed:
            return self._immediate_result(call, "failed", "wonderbot_control_closed")
        if self._exclusive_owner and self._exclusive_owner != normalized_owner:
            return self._immediate_result(call, "failed", "wonderbot_skill_owns_control")
        if self._busy:
            return self._immediate_result(call, "failed", "wonderbot_busy")
        try:
            frames, details = self._build_commands(call)
        except ValueError as exc:
            return self._immediate_result(call, "rejected", str(exc))
        self._busy = True
        return await self._execute(call, frames, details, publish=False)

    def set_result_sink(self, sink: ResultSink | None) -> None:
        self._result_sink = sink

    def set_pose_memory_sink(
        self,
        sink: Callable[..., Awaitable[None] | None] | None,
    ) -> None:
        self._pose_memory_sink = sink

    async def cancel(self, call_id: str):
        names = {f"wonderbot-tool-{call_id}", f"wonderbot-preempt-{call_id}"}
        tasks = [task for task in tuple(self._tasks) if task.get_name() in names]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._transport.send(command_motion(DIR_STOP))

    async def close(self) -> None:
        """Stop in-flight motion but keep the BLE session alive."""
        await self._stop_inflight()

    async def shutdown(self) -> None:
        self._closed = True
        await self._stop_inflight()
        await self._transport.close()
        self._state.note_disconnect("蓝牙会话已关闭")

    async def _stop_inflight(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await self._transport.send(command_motion(DIR_STOP))
        except Exception:
            pass
        self._busy = False

    async def _preempt_exclusive_then_motion(self, call: ToolCall) -> None:
        """Cancel a closed-loop skill so a direct motion command can run."""

        try:
            if self._exclusive_canceller is not None:
                await self._exclusive_canceller()
        except Exception:
            pass
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and (self._exclusive_owner or self._busy):
            await asyncio.sleep(0.02)
        action = str(call.arguments.get("action") or "")
        if action == "stop":
            await self._cancel_exclusive_from_stop(call)
            return
        if self._closed or self._exclusive_owner or self._busy:
            if self._result_sink is not None:
                await self._result_sink(self._immediate_result(
                    call,
                    "failed",
                    "wonderbot_skill_owns_control" if self._exclusive_owner else "wonderbot_busy",
                ))
            return
        try:
            frames, details = self._build_commands(call)
        except ValueError as exc:
            if self._result_sink is not None:
                await self._result_sink(self._immediate_result(call, "rejected", str(exc)))
            return
        self._busy = True
        await self._execute(call, frames, details)

    async def _cancel_exclusive_from_stop(self, call: ToolCall) -> None:
        status, error = "completed", ""
        try:
            if self._exclusive_canceller is not None:
                await self._exclusive_canceller()
            await self._transport.send(command_motion(DIR_STOP))
            self._state.direction = DIR_STOP
        except Exception as exc:
            status, error = "failed", str(exc)
        if self._result_sink is not None:
            await self._result_sink(ToolResult(
                call_id=call.call_id,
                tool_name=call.name,
                status=status,
                session_id=call.session_id,
                timestamp_ms=int(time.time() * 1000),
                details={"cancelled_exclusive_skill": status == "completed"},
                error=error,
            ))

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": not self._closed,
            "busy": self._busy,
            "exclusive_owner": self._exclusive_owner,
            **self._state.snapshot(),
        }

    def _build_commands(self, call: ToolCall) -> tuple[list[bytes], dict[str, Any]]:
        arguments = call.arguments
        if call.name == "wonderbot_motion":
            action = str(arguments.get("action") or "")
            if action not in _MOTION_DIRECTIONS:
                raise ValueError("invalid_motion_action")
            direction = _MOTION_DIRECTIONS[action]
            if direction == DIR_STOP:
                duration_ms = 0
            elif action in _ROTATE_ACTIONS:
                duration_ms = ROTATE_DURATION_MS
            else:
                duration_ms = MOVE_DURATION_MS
            until_yaw_delta_deg: float | None = None
            if "_until_yaw_delta_deg" in arguments and direction != DIR_STOP:
                until_yaw_delta_deg = abs(float(arguments["_until_yaw_delta_deg"]))
                duration_ms = max(400, min(int(arguments.get("_duration_ms") or 2500), MAX_YAW_HOLD_MS))
            elif "_duration_ms" in arguments and direction != DIR_STOP:
                duration_ms = max(80, min(int(arguments["_duration_ms"]), MAX_PULSE_DURATION_MS))
            speed = self._state.speed
            if "speed" in arguments:
                speed = _integer(arguments["speed"], "speed")
            stop_distance_mm = int(
                arguments.get("_stop_distance_mm", self._state.soft_stop_distance_mm)
            )
            if direction != DIR_STOP and speed < MINIMUM_MOTION_SPEED:
                raise ValueError("motion_speed_must_be_at_least_30")
            obstacle_stopped = (
                direction in FRONT_APPROACH_DIRECTIONS
                and self._state.front_distance_at_or_below(stop_distance_mm)
            )
            if obstacle_stopped:
                frames = [command_motion(DIR_STOP)]
            else:
                frames = [command_motion(direction)]
                if direction != DIR_STOP:
                    frames.insert(0, command_speed(speed))
            return frames, {
                "action": action,
                "direction": direction,
                "duration_ms": duration_ms,
                "speed": speed,
                "stop_distance_mm": stop_distance_mm,
                "obstacle_stopped": obstacle_stopped,
                "until_yaw_delta_deg": until_yaw_delta_deg,
            }
        if call.name == "wonderbot_servo":
            return self._build_servo_command(call.arguments)
        if call.name == "wonderbot_configure":
            frames: list[bytes] = []
            details: dict[str, Any] = {}
            if "speed" in arguments:
                speed = _integer(arguments["speed"], "speed")
                if speed < MINIMUM_MOTION_SPEED:
                    raise ValueError("configured_speed_must_be_at_least_30")
                frames.append(command_speed(speed))
                details["speed"] = speed
            if "rgb" in arguments:
                rgb = arguments["rgb"]
                if not isinstance(rgb, list) or len(rgb) != 3:
                    raise ValueError("rgb_requires_three_values")
                colors = tuple(_integer(value, "rgb") for value in rgb)
                frames.append(command_rgb(*colors))
                details["rgb"] = colors
            if "avoidance_enabled" in arguments:
                enabled = arguments["avoidance_enabled"]
                if not isinstance(enabled, bool):
                    raise ValueError("avoidance_enabled_must_be_boolean")
                if enabled:
                    raise ValueError("firmware_avoidance_must_remain_disabled")
                frames.append(command_avoidance(enabled))
                details["avoidance_enabled"] = enabled
            if not frames:
                raise ValueError("configure_requires_an_option")
            return frames, details
        if call.name == "wonderbot_get_status":
            return [command_request_status()], {}
        raise ValueError("unsupported_wonderbot_tool")

    async def _execute(
        self,
        call: ToolCall,
        frames: list[bytes],
        details: dict[str, Any],
        *,
        publish: bool = True,
    ) -> ToolResult:
        status = "failed"
        error = ""
        motion_active = False
        before_pose = None
        action = str(details.get("action") or "")
        track_motion = call.name == "wonderbot_motion" and action not in {"", "stop"}
        if track_motion:
            before_pose = self._state.pose_snapshot()
        try:
            for frame in frames:
                await self._transport.send(frame)
            if call.name == "wonderbot_motion":
                self._state.speed = details["speed"]
                self._state.direction = details["direction"]
                if details["direction"] != DIR_STOP and not details.get("obstacle_stopped"):
                    motion_active = True
                    if await self._hold_motion(
                        details["direction"],
                        details["duration_ms"],
                        stop_distance_mm=int(
                            details.get(
                                "stop_distance_mm",
                                self._state.soft_stop_distance_mm,
                            )
                        ),
                        until_yaw_delta_deg=details.get("until_yaw_delta_deg"),
                    ):
                        details["obstacle_stopped"] = True
                    await self._transport.send(command_motion(DIR_STOP))
                    motion_active = False
                    self._state.direction = DIR_STOP
                    details["auto_stopped"] = True
                elif details.get("obstacle_stopped"):
                    self._state.direction = DIR_STOP
                    details["auto_stopped"] = True
            self._state.note_connected()
            self._apply_local_state(call, details)
            status = "completed"
            if call.name == "wonderbot_servo":
                details.update(self._state.servo_window())
            if track_motion and before_pose is not None:
                after_pose = self._state.pose_snapshot()
                trace = self._state.record_action(
                    action=action,
                    tool=call.name,
                    before=before_pose,
                    after=after_pose,
                    call_id=call.call_id,
                    obstacle_stopped=bool(details.get("obstacle_stopped")),
                )
                details["pose_trace"] = trace.as_dict()
                if bool(details.get("obstacle_stopped")):
                    self._state.note_hit("obstacle_stopped", now_ms=after_pose.sample_ts_ms)
            details["state"] = self._state.snapshot()
        except asyncio.CancelledError:
            status, error = "cancelled", "cancelled"
            raise
        except Exception as exc:
            error = model_facing_ble_error(exc, self._transport.reconnect_timeout_sec)
            self._state.note_disconnect(error)
            details["hint"] = error
        finally:
            # 先归还占用再做可能被取消的 await，否则二次取消会让底盘永久 busy。
            self._busy = False
            resume = getattr(self._transport, "resume_status_reporting", None)
            if callable(resume):
                resume()
            if motion_active:
                self._state.direction = DIR_STOP
                try:
                    await self._transport.send(command_motion(DIR_STOP))
                    details["auto_stopped"] = True
                except asyncio.CancelledError:
                    details["stop_error"] = "cancelled"
                except Exception as stop_exc:
                    details["stop_error"] = str(stop_exc)
            result = ToolResult(
                call_id=call.call_id,
                tool_name=call.name,
                status=status,
                session_id=call.session_id,
                timestamp_ms=int(time.time() * 1000),
                details=details,
                error=error,
            )
            if publish and self._result_sink is not None:
                await self._result_sink(result)
            if publish and track_motion:
                await self.emit_pose_memory(
                    self._state.drain_action_traces(),
                    tool=call.name,
                    session_id=call.session_id,
                )
        return result

    async def emit_pose_memory(
        self,
        traces: list[Any],
        *,
        tool: str,
        session_id: str = "",
    ) -> None:
        sink = self._pose_memory_sink
        if sink is None or not traces:
            return
        from .uwb.pose import build_pose_chunk_payload

        payload = build_pose_chunk_payload(traces, tool=tool, session_id=session_id)
        result = sink(payload)
        if inspect.isawaitable(result):
            await result
        print(f"[wonderbot] 空间轨迹已写入记忆 {payload['chunk_id']}", flush=True)

    @staticmethod
    def _immediate_result(call: ToolCall, status: str, error: str) -> ToolResult:
        return ToolResult(
            call_id=call.call_id,
            tool_name=call.name,
            status=status,
            session_id=call.session_id,
            timestamp_ms=int(time.time() * 1000),
            error=error,
        )

    def _apply_local_state(self, call: ToolCall, details: dict[str, Any]) -> None:
        if call.name == "wonderbot_motion":
            self._state.direction = (
                DIR_STOP if details["direction"] != DIR_STOP else details["direction"]
            )
        elif call.name == "wonderbot_servo":
            self._state.servo_angle = details["servo_angle"]
        elif call.name == "wonderbot_configure":
            if "speed" in details:
                self._state.speed = details["speed"]
            if "avoidance_enabled" in details:
                self._state.avoidance_enabled = details["avoidance_enabled"]

    def _build_servo_command(self, arguments: dict[str, Any]) -> tuple[list[bytes], dict[str, Any]]:
        previous = self._state.servo_angle
        if "angle" in arguments:
            angle = _integer(arguments["angle"], "angle")
            if angle > SERVO_MAX_ANGLE:
                raise ValueError("servo_up_exceeds_max")
            if angle < SERVO_MIN_ANGLE:
                raise ValueError("servo_down_exceeds_min")
            return [command_servo(angle)], {
                "direction": "absolute",
                "delta": angle - previous,
                "previous_angle": previous,
                "servo_angle": angle,
                "hint": "左右看请原地旋转",
            }
        direction = str(arguments.get("direction") or "")
        if direction not in _SERVO_DIRECTIONS:
            raise ValueError("servo_direction_must_be_up_or_down")
        delta = _SERVO_DIRECTIONS[direction]
        angle = previous + delta
        if angle > SERVO_MAX_ANGLE:
            raise ValueError("servo_up_exceeds_max")
        if angle < SERVO_MIN_ANGLE:
            raise ValueError("servo_down_exceeds_min")
        return [command_servo(angle)], {
            "direction": direction,
            "delta": delta,
            "previous_angle": previous,
            "servo_angle": angle,
            "hint": "左右看请原地旋转",
        }

    async def _hold_motion(
        self,
        direction: int,
        duration_ms: int,
        *,
        stop_distance_mm: int,
        until_yaw_delta_deg: float | None = None,
    ) -> bool:
        """Hold a direction until timeout, yaw delta, or a front obstacle.

        Status (D|$) is not requested during the pulse: it re-asserts the last
        servo frame and steals motor PWM, so only some wheels keep turning.
        """
        deadline = time.monotonic() + (duration_ms / 1000)
        watch_front = direction in FRONT_APPROACH_DIRECTIONS
        start_yaw = None
        if until_yaw_delta_deg is not None:
            imu = self._state.imu
            if imu is not None:
                start_yaw = float(imu.yaw_deg)
            lead = min(10.0, max(2.0, float(until_yaw_delta_deg) * 0.15))
            yaw_target = max(0.0, float(until_yaw_delta_deg) - lead)
        else:
            lead = 0.0
            yaw_target = 0.0
        while True:
            if watch_front and self._state.front_distance_at_or_below(stop_distance_mm):
                return True
            if start_yaw is not None:
                imu = self._state.imu
                if imu is not None:
                    progressed = abs(wrap_deg(float(imu.yaw_deg) - start_yaw))
                    if progressed >= yaw_target:
                        return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(MOTION_HOLD_INTERVAL_SEC, remaining))
            if watch_front and self._state.front_distance_at_or_below(stop_distance_mm):
                return True
            if start_yaw is not None:
                imu = self._state.imu
                if imu is not None:
                    progressed = abs(wrap_deg(float(imu.yaw_deg) - start_yaw))
                    if progressed >= yaw_target:
                        return False
            if deadline - time.monotonic() <= 0:
                return False
            await self._transport.send(command_motion(direction))


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}_must_be_an_integer")
    return value


def model_facing_ble_error(exc: Exception, timeout_sec: float) -> str:
    return (
        f"蓝牙小车已断开，并在{timeout_sec:g}秒内重连失败，当前无法移动或调节支架。"
        f"底层原因：{exc}。"
        "请告诉用户检查小车是否开机、是否在附近，不要假装已经完成动作。"
    )
