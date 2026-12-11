# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from devices.common.contracts import ControlDispatch, ResultSink, ToolCall, ToolResult
from utils.observer import emit_event

from .control import WonderBotControlHandler
from .state import SERVO_MAX_ANGLE, SERVO_MIN_ANGLE, WonderBotState
from .uwb.geometry import wrap_deg
from .uwb.pose import plan_return_route


_TOOL_TO_SKILL = {
    "wonderbot_straight_until_collision": "straight_until_collision",
    "wonderbot_straight_until_destination": "straight_until_destination",
    "wonderbot_straight_until_target": "straight_until_target",
    "wonderbot_obstacle_get_around": "obstacle_get_around",
    "wonderbot_follow_person": "follow_person",
}
_EXCLUSIVE_SKILLS = set(_TOOL_TO_SKILL.values()) - {"stop"}
# 靠认画面工作的技能不要把支架压到最低。
_VISUAL_SEARCH_SKILLS = {
    "straight_until_target",
    "follow_person",
}
# 对准统一用“画面宽度的比例”作误差尺度：0.1 = 目标中心偏离瞄准点十分之一个画面宽。
# 人脸 bbox 与 VL bbox 都换算到这个尺度，不再混用 VL 自报的 -1~1 标量。
_ALIGN_DEADZONE = 0.06
_ALIGN_RECENTER = 0.10
# 瞄准点在画面中心偏左 0.08 画面宽（offset 负=左）。
_ALIGN_AIM_X = -0.08
# 目标被画面边缘截断时，可见部分的中心偏向画面内侧，真实中心还在更外面。
_ALIGN_EDGE_BIAS = 0.04
_ALIGN_EDGE_MARGIN = 0.02
# 竖直方向靠舵机；水平进死区后才修俯仰，避免两个轴互相打断。
_ALIGN_PITCH_DEADZONE = 0.16
_ALIGN_SERVO_UNITS_PER_FRAME = 45.0
_ALIGN_SERVO_MIN_UNITS = 3
_ALIGN_SERVO_MAX_UNITS = 12
_ALIGN_MAX_PITCH_STEPS = 1
# VL 框心噪声大，一次只打一半误差，避免左右横跳。
_ALIGN_DAMPING = 0.5
# 相机水平视场角与底盘转速，都需要按实车标定；对准和“最短转向”都依赖这两个数。
_CAMERA_HFOV_DEG = 62.0
_ROTATE_STEP_DEG = 60.0
_FULL_CIRCLE_DEG = 360.0
_ROTATE_MIN_TRIM_DEG = 4.0
# 目标框够大就直接算“看清了”，不再只信模型自报的 clear。
_CLEAR_AREA_RATIO = 0.12
_CLEAR_HEIGHT_RATIO = 0.40
_FACE_COOLDOWN_SEC = 0.9
_FACE_PITCH_DEADZONE = 0.20
_FACE_SERVO_STEP_DEG = 5
_LOOK_EVERY_FORWARD_STEPS = 2
_FRAME_SETTLE_SEC = 0.3
_VISION_MIN_GAP_SEC = 0.3
_VISION_MAX_TOKENS = 256
_VISION_MIN_CONFIDENCE = 0.55
_VISION_SUSPECT_CONFIDENCE = 0.30
_VISION_TIMEOUT_SEC = 12.0
# Qwen3-VL grounding：相对坐标 0-1000，pixel = value / 1000 * 该图宽或高。
_QWEN_BBOX_SCALE = 1000.0
_QWEN_BBOX_RULES = (
    "bbox 使用 Qwen3-VL grounding 统一相对坐标：[x1,y1,x2,y2]，整数 0 到 1000，"
    "不是像素，也不是 0-1。换算：pixel_x=x/1000*图片宽，pixel_y=y/1000*图片高。"
    "原点左上，x 向右、y 向下，x1<x2 且 y1<y2。"
)
# 对准用两段式：整图粗框后裁块再框一次，近处大目标不会把桌子算进中心。
_LOCATE_REFINE_PAD = 0.18
_LOCATE_REFINE_MAX_CROP_AREA = 0.88
_LOCATE_REFINE_MIN_SEC = 1.4
# 扫描时先转着攒帧、最后一次多图判定，把整圈的 VL 调用从每步一次降到每批一次。
_SCAN_BATCH_FRAMES = 3
_SCAN_VISION_TIMEOUT_SEC = 20.0
_SCAN_ROTATE_DURATION_MS = 400
_SCAN_MAX_STEPS_DEFAULT = 3
_SCAN_JPEG_MAX_EDGE = 640
_FRAME_STATIC_MAX_DELTA = 0.045
# 无 IMU 时仍按旧标定：约 22°/400ms。
_ROTATE_FALLBACK_CHUNK_DEG = 22.0
_ROTATE_MS_PER_DEG = _SCAN_ROTATE_DURATION_MS / _ROTATE_FALLBACK_CHUNK_DEG
# 脉宽由“误差换算成角度”再乘每度耗时得到，不再用无量纲增益。
_ALIGN_MAX_DURATION_MS = 260
_ALIGN_MIN_DURATION_MS = 80
_ALIGN_MAX_RECENTER_ROUNDS = 2
_LOST_RECHECK_SEC = 0.35
# 平移绕障：小步慢走；正前方超声波到 200mm 再同向补走约 150mm。
_OBSTACLE_STEP_DURATION_MS = 280
_OBSTACLE_SPEED = 35
_OBSTACLE_SETTLE_SEC = 0.4
_OBSTACLE_MAX_STEPS_DEFAULT = 8
# 绕障“前方有东西”用 250mm，比急停 200mm 更松，桌面纸箱这类近物也能触发平移。
_OBSTACLE_FRONT_MM = 250
# 正前方读数大于 200mm 视为波束离开障碍正面，再向侧面补 150mm。
_OBSTACLE_OPEN_MM = 200
_OBSTACLE_CLEARANCE_MM = 150
# 速度 100 时侧移约 400mm/s（由 speed80、500ms≈160mm 反推），用来把毫米换成脉宽。
_STRAFE_MM_PER_SEC_AT_100 = 400
_DRIVE_MM_PER_SEC_AT_100 = 350
_OBSTACLE_CLEAR_CONFIRMS = 1
# 画面水平中心附近视为直行路径；框和这条带有重叠且足够大，才算挡路。
_PATH_CORRIDOR_X1 = 0.32
_PATH_CORRIDOR_X2 = 0.68
_PATH_MIN_HEIGHT_RATIO = 0.16
_PATH_MIN_AREA_RATIO = 0.04
# 对准最多吃掉这一截，剩下留给前进；否则 VL 两三次就把 30s 技能超时耗光。
_ALIGN_MAX_SEC = 6.0
_DRIVE_RESERVE_SEC = 12.0
# 顶到箱子时超声波经常停在几十到两百毫米，到不了 45mm 接触阈值。
_STALL_NEAR_MM = 280
_STALL_EPS_MM = 12
_STALL_STEPS = 2
# 碰撞分级逼近：远/中/近/微步。stall 只用来切微步，不直接判成功。
_COLLISION_FAR_MM = 400
_COLLISION_MID_MM = 150
_COLLISION_STEP_FAR_MS = 360
_COLLISION_STEP_MID_MS = 240
_COLLISION_STEP_NEAR_MS = 160
_COLLISION_STEP_MICRO_MS = 100
_COLLISION_MIN_STEP_MS = 80
_COLLISION_STEP_SHRINK = 0.82
_COLLISION_MICRO_SPEED = 30
_COLLISION_BLIND_MIN_SEEN_MM = 250
_COLLISION_MICRO_ENTER_MM = 120
# 每步之后停半秒再读超声波，用读数决定要不要再拱，而不是靠撞上才停。
_COLLISION_SETTLE_SEC = 0.5
_COLLISION_BLIND_STREAK = 2
_COLLISION_MICRO_MAX_STEPS = 4
_COLLISION_VL_EVERY = 2
_COLLISION_VL_VETO_MAX = 1
_COLLISION_VL_TIMEOUT_SEC = 8.0


class WonderBotSkillRuntime:
    """Deterministic long-running skills layered over safe WonderBot primitives."""

    def __init__(
        self,
        *,
        control: WonderBotControlHandler,
        state: WonderBotState,
        observer: Any | None = None,
    ) -> None:
        self._control = control
        self._state = state
        self._observer = observer
        self._result_sink: ResultSink | None = None
        self._mission_provider: Callable[[], Any] | None = None
        self._frame_provider: Callable[[], bytes | None] | None = None
        self._llm_client: Any | None = None
        self._closed = False
        self._active_task: asyncio.Task[None] | None = None
        self._active_call_id = ""
        self._face_enabled = False
        self._face_target = "auto"
        self._face_annotation: dict[str, Any] | None = None
        self._face_task: asyncio.Task[None] | None = None
        self._face_last_action_at = 0.0
        self._face_cooldown_sec = _FACE_COOLDOWN_SEC
        self._servo_parked_for_goal = False
        self._face_annotation_at = 0.0
        self._view_changed_at = 0.0
        self._vl_calls = 0
        self._vl_time_ms = 0.0
        self._motion_time_ms = 0.0
        self._last_vl_at = 0.0

    def bind_runtime(
        self,
        *,
        mission_provider: Callable[[], Any] | None = None,
        frame_provider: Callable[[], bytes | None] | None = None,
        llm_client: Any | None = None,
    ) -> None:
        self._mission_provider = mission_provider
        self._frame_provider = frame_provider
        self._llm_client = llm_client

    def set_result_sink(self, sink: ResultSink | None) -> None:
        self._result_sink = sink

    def schedule(self, call: ToolCall) -> ControlDispatch:
        if self._closed:
            return ControlDispatch(status="failed", reason="wonderbot_skills_closed")
        if call.name == "wonderbot_face_center":
            task = asyncio.create_task(
                self._configure_face_center(call),
                name=f"wonderbot-face-center-{call.call_id}",
            )
            task.add_done_callback(self._consume_task)
            return ControlDispatch(status="accepted")
        skill = _TOOL_TO_SKILL.get(call.name, "")
        if not skill:
            return ControlDispatch(status="rejected", reason="unsupported_wonderbot_skill_tool")
        if skill not in _EXCLUSIVE_SKILLS:
            return ControlDispatch(status="rejected", reason="invalid_wonderbot_skill")
        if self._active_task is not None and not self._active_task.done():
            return ControlDispatch(
                status="failed",
                reason="wonderbot_skill_busy",
                details={"active_call_id": self._active_call_id},
            )
        owner = f"skill:{call.call_id}"
        if not self._control.claim(owner):
            return ControlDispatch(status="failed", reason="wonderbot_busy")
        self._active_call_id = call.call_id
        self._active_task = asyncio.create_task(
            self._run_exclusive(call, owner),
            name=f"wonderbot-skill-{skill}-{call.call_id}",
        )
        self._active_task.add_done_callback(self._consume_active_task)
        return ControlDispatch(status="accepted", details={"skill": skill})

    def accept_face_annotation(self, annotation: dict[str, Any]) -> None:
        if self._closed or not isinstance(annotation, dict):
            return
        self._face_annotation = dict(annotation)
        self._face_annotation_at = time.monotonic()
        if self._face_enabled and self._has_active_mission():
            self._schedule_park_for_goal()
            return
        self._servo_parked_for_goal = False
        if not self._face_enabled or self._control.exclusive_owner:
            return
        if self._face_task is not None and not self._face_task.done():
            return
        if time.monotonic() - self._face_last_action_at < self._face_cooldown_sec:
            return
        self._face_task = asyncio.create_task(
            self._center_latest_face(),
            name="wonderbot-face-center-step",
        )
        self._face_task.add_done_callback(self._consume_task)

    def accept_asr_signal(self, signal: Any) -> None:
        """Arm idle face centering when the wake name is heard."""

        if self._closed or str(getattr(signal, "kind", "")) != "speech_final":
            return
        text = str(getattr(signal, "text", "") or "").casefold()
        if "小欧" in text and not self._has_active_mission():
            self._face_enabled = True
            self._face_target = "auto"

    async def cancel(self, call_id: str):
        if self._active_call_id == call_id:
            await self.cancel_active()

    async def close(self) -> None:
        """Stop current work while keeping the SDK reusable after pipeline restart."""

        was_face_enabled = self._face_enabled
        self._face_enabled = False
        tasks = [
            task
            for task in (self._active_task, self._face_task)
            if task is not None and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._stop_motion()
        if was_face_enabled:
            await self._park_servo_lowest()

    async def shutdown(self) -> None:
        self._closed = True
        await self.close()

    async def cancel_active(self) -> None:
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def snapshot(self) -> dict[str, Any]:
        active = self._active_task is not None and not self._active_task.done()
        return {
            "enabled": not self._closed,
            "active": active,
            "active_call_id": self._active_call_id if active else "",
            "face_center_enabled": self._face_enabled,
            "face_center_target": self._face_target,
            "face_center_paused_by_mission": self._has_active_mission(),
            "control_owner": self._control.exclusive_owner,
        }

    async def _configure_face_center(self, call: ToolCall) -> None:
        enabled = bool(call.arguments.get("enabled"))
        target = str(call.arguments.get("target") or "auto").strip() or "auto"
        if enabled and self._has_active_mission():
            await self._publish(ToolResult(
                call_id=call.call_id,
                tool_name=call.name,
                status="rejected",
                session_id=call.session_id,
                timestamp_ms=_now_ms(),
                details={"enabled": False, "target": target},
                error="face_center_paused_by_active_goal",
            ))
            return
        self._face_enabled = enabled
        self._face_target = target
        if not enabled:
            self._servo_parked_for_goal = False
            await self._stop_motion()
            await self._park_servo_lowest(call)
        await self._publish(ToolResult(
            call_id=call.call_id,
            tool_name=call.name,
            status="completed",
            session_id=call.session_id,
            timestamp_ms=_now_ms(),
            details={"enabled": enabled, "target": target},
        ))

    async def _run_exclusive(self, call: ToolCall, owner: str) -> None:
        started = time.monotonic()
        skill = _TOOL_TO_SKILL.get(call.name, "")
        outcome = "failed"
        details: dict[str, Any] = {"skill": skill}
        error = ""
        emit_event(
            "wonderbot",
            "skill_started",
            {"call_id": call.call_id, "skill": skill},
            observer=self._observer,
        )
        try:
            self._reset_budget()
            timeout_sec = _bounded_float(call.arguments.get("timeout_sec"), 30.0, 3.0, 120.0)
            speed = _bounded_int(call.arguments.get("speed"), 55, 30, 100)
            deadline = time.monotonic() + timeout_sec
            if self._has_active_mission() and skill not in _VISUAL_SEARCH_SKILLS:
                await self._park_servo_lowest(call, owner=owner)
            if skill == "straight_until_collision":
                contact_mm = _bounded_int(
                    call.arguments.get("contact_distance_mm"),
                    40,
                    20,
                    150,
                )
                outcome, details = await self._straight_until_collision(
                    call,
                    owner,
                    deadline=deadline,
                    speed=min(speed, 45),
                    threshold_mm=contact_mm,
                )
            elif skill == "straight_until_destination":
                standoff = self._state.soft_stop_distance_mm
                outcome, details = await self._drive_until_distance(
                    call,
                    owner,
                    deadline=deadline,
                    speed=speed,
                    threshold_mm=standoff,
                    success="stopped_standoff",
                    stall_near_mm=standoff + 50,
                )
            elif skill == "straight_until_target":
                outcome, details = await self._straight_until_target(
                    call,
                    owner,
                    deadline=deadline,
                    speed=min(speed, 55),
                )
            elif skill == "follow_person":
                outcome, details = await self._follow_person(
                    call,
                    owner,
                    deadline=deadline,
                    speed=min(speed, 55),
                )
            else:
                outcome, details = await self._obstacle_get_around(
                    call,
                    owner,
                    deadline=deadline,
                    speed=min(speed, _OBSTACLE_SPEED),
                )
        except asyncio.CancelledError:
            outcome, error = "cancelled", "cancelled"
        except Exception as exc:
            outcome, error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            self._control.release(owner)
            await self._stop_motion(owner=owner)
            details = {
                **details,
                "skill": skill,
                "outcome": outcome,
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "last_distance_mm": self._state.fresh_front_distance(),
                **self._budget_details(),
            }
            traces = self._state.drain_action_traces()
            if traces:
                details["pose_trace_count"] = len(traces)
                await self._control.emit_pose_memory(
                    traces,
                    tool=call.name,
                    session_id=call.session_id,
                )
            emit_event(
                "wonderbot",
                "skill_completed",
                {"call_id": call.call_id, **details, "error": error},
                observer=self._observer,
            )
            await self._publish(ToolResult(
                call_id=call.call_id,
                tool_name=call.name,
                status="cancelled" if outcome == "cancelled" else (
                    "failed" if outcome == "failed" else "completed"
                ),
                session_id=call.session_id,
                timestamp_ms=_now_ms(),
                details=_model_facing_details(details),
                error=error,
            ))

    async def _straight_until_collision(
        self,
        call: ToolCall,
        owner: str,
        *,
        deadline: float,
        speed: int,
        threshold_mm: int,
    ) -> tuple[str, dict[str, Any]]:
        self._state.mark_safe_pose()
        align_meta: dict[str, Any] = {}
        target = str(call.arguments.get("target") or "").strip()
        if target:
            align_deadline = self._align_deadline(deadline)
            visible, _clear, evidence = await self._target_view_state(
                target,
                timeout_sec=max(1.0, align_deadline - time.monotonic()),
            )
            if not visible:
                return "target_not_in_view", {
                    "target": target,
                    "evidence": evidence,
                }
            align_status, align_steps, evidence = await self._align_target(
                call,
                owner,
                target,
                deadline=align_deadline,
                speed=min(speed, 60),
                seed=evidence,
                confirm_lost=False,
            )
            align_meta = {
                "target": target,
                "align": align_status,
                "align_steps": align_steps,
                "evidence": evidence,
            }
            if align_status == "lost":
                return "target_not_in_view", align_meta
            if align_status == "failed":
                return "failed", align_meta

        min_seen: int | None = None
        blind_streak = 0
        micro_mode = False
        micro_steps = 0
        vl_vetoes = 0
        steps = 0
        previous: int | None = None
        distance: int | None = None

        def _hit(stop: str, extra: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
            payload: dict[str, Any] = {
                "steps": steps,
                "threshold_mm": threshold_mm,
                "stop": stop,
                "min_seen_mm": min_seen,
                "distance_mm": distance,
                "micro_mode": micro_mode,
                **align_meta,
            }
            if extra:
                payload.update(extra)
            self._remember_hit(stop)
            payload["motion_plan"] = self._state.return_plan()
            return "stopped_contact", payload

        async def _arbitrate(stop: str) -> tuple[str, dict[str, Any]] | None:
            nonlocal vl_vetoes, micro_mode
            commit, evidence = await self._collision_arbitrate_contact(
                target,
                remaining_sec=deadline - time.monotonic(),
                vetoes=vl_vetoes,
            )
            if commit:
                return _hit(stop, {"evidence": evidence} if evidence else None)
            vl_vetoes += 1
            micro_mode = True
            return None

        while time.monotonic() < deadline:
            distance = await self._settled_distance(call, owner, careful=True)
            if distance is not None and distance > 0:
                blind_streak = 0
                min_seen = distance if min_seen is None else min(min_seen, distance)
            else:
                blind_streak += 1

            if distance is not None and 0 < distance <= threshold_mm:
                return _hit("distance")
            if (
                blind_streak >= _COLLISION_BLIND_STREAK
                and min_seen is not None
                and min_seen <= _COLLISION_BLIND_MIN_SEEN_MM
            ):
                hit = await _arbitrate("contact_blind")
                if hit is not None:
                    return hit
                blind_streak = 0
            if (
                previous is not None
                and previous <= _STALL_NEAR_MM
                and _collision_no_progress(previous, distance)
            ):
                hit = await _arbitrate("pressed")
                if hit is not None:
                    return hit
            if (
                not micro_mode
                and distance is not None
                and 0 < distance <= _COLLISION_MICRO_ENTER_MM
            ):
                micro_mode = True
            if micro_mode and micro_steps >= _COLLISION_MICRO_MAX_STEPS:
                return _hit("micro_budget", {"evidence": {"source": "micro_budget"}})

            duration_ms, step_speed = _collision_step(
                distance,
                threshold_mm,
                speed,
                micro_mode=micro_mode,
                step_index=steps,
            )
            result = await self._motion_step(
                call,
                owner,
                action="forward",
                speed=step_speed,
                duration_ms=duration_ms,
                stop_distance_mm=threshold_mm,
            )
            steps += 1
            if result.status != "completed":
                return "failed", {
                    "steps": steps,
                    "step_error": result.error,
                    **align_meta,
                }
            if result.details.get("obstacle_stopped"):
                fresh = self._state.fresh_front_distance()
                if fresh is not None:
                    distance = fresh
                return _hit("obstacle_stopped")
            if micro_mode:
                micro_steps += 1
                if micro_steps % _COLLISION_VL_EVERY == 0:
                    contact, evidence = await self._vision_contact(
                        target,
                        timeout_sec=min(
                            _COLLISION_VL_TIMEOUT_SEC,
                            max(1.0, deadline - time.monotonic()),
                        ),
                    )
                    if contact:
                        return _hit("visual", {"evidence": evidence})
            previous = distance

        return "timeout", {
            "steps": steps,
            "threshold_mm": threshold_mm,
            "min_seen_mm": min_seen,
            "micro_mode": micro_mode,
            **align_meta,
        }

    async def _collision_arbitrate_contact(
        self,
        target: str,
        *,
        remaining_sec: float,
        vetoes: int,
    ) -> tuple[bool, dict[str, Any]]:
        """VL 确认疑似接触。不可用则采信超声波；否决有限次后仍采信超声波。"""

        if remaining_sec < 2.0:
            return True, {"source": "skipped_budget"}
        contact, evidence = await self._vision_contact(
            target,
            timeout_sec=min(_COLLISION_VL_TIMEOUT_SEC, max(1.0, remaining_sec)),
        )
        source = str(evidence.get("source") or "")
        if source in {"unavailable", "no_frame", "vl_error", "vl_unparsed"}:
            return True, evidence
        if contact:
            return True, evidence
        if vetoes >= _COLLISION_VL_VETO_MAX:
            return True, {**evidence, "veto_exhausted": True}
        return False, evidence

    async def _drive_until_distance(
        self,
        call: ToolCall,
        owner: str,
        *,
        deadline: float,
        speed: int,
        threshold_mm: int,
        success: str,
        pulse_stop_distance_mm: int | None = None,
        accept_obstacle_stop: bool = True,
        stall_near_mm: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        self._state.mark_safe_pose()
        valid_readings = 0
        steps = 0
        stalled = 0
        stall_window = _STALL_NEAR_MM if stall_near_mm is None else max(threshold_mm, stall_near_mm)
        align_meta: dict[str, Any] = {}
        target = str(call.arguments.get("target") or "").strip()
        if target:
            align_deadline = self._align_deadline(deadline)
            visible, _clear, evidence = await self._target_view_state(
                target,
                timeout_sec=max(1.0, align_deadline - time.monotonic()),
            )
            if not visible:
                return "target_not_in_view", {
                    "target": target,
                    "evidence": evidence,
                }
            align_status, align_steps, evidence = await self._align_target(
                call,
                owner,
                target,
                deadline=align_deadline,
                speed=min(speed, 60),
                seed=evidence,
                confirm_lost=False,
            )
            align_meta = {
                "target": target,
                "align": align_status,
                "align_steps": align_steps,
                "evidence": evidence,
            }
            if align_status == "lost":
                return "target_not_in_view", align_meta
            if align_status == "failed":
                return "failed", align_meta
        distance = await self._refresh_distance(call, owner)
        while time.monotonic() < deadline:
            if distance is not None:
                valid_readings += 1
                if distance > 0 and distance <= threshold_mm:
                    return success, {
                        "steps": steps,
                        "threshold_mm": threshold_mm,
                        "stop": "distance",
                        **align_meta,
                    }
            elif valid_readings == 0 and steps >= 3:
                return "ultrasonic_invalid", {
                    "steps": steps,
                    "threshold_mm": threshold_mm,
                    **align_meta,
                }
            result = await self._motion_step(
                call,
                owner,
                action="forward",
                speed=speed,
                stop_distance_mm=(
                    threshold_mm if pulse_stop_distance_mm is None
                    else pulse_stop_distance_mm
                ),
            )
            steps += 1
            if result.status != "completed":
                return "failed", {
                    "steps": steps,
                    "step_error": result.error,
                    **align_meta,
                }
            previous = distance
            distance = self._state.fresh_front_distance()
            if distance is None:
                distance = await self._refresh_distance(call, owner)
            if accept_obstacle_stop and result.details.get("obstacle_stopped"):
                self._remember_hit("obstacle_stopped")
                return success, {
                    "steps": steps,
                    "threshold_mm": threshold_mm,
                    "stop": "obstacle_stopped",
                    "motion_plan": self._state.return_plan(),
                    **align_meta,
                }
            if (
                previous is not None
                and distance is not None
                and previous <= stall_window
            ):
                if distance >= previous - _STALL_EPS_MM:
                    stalled += 1
                else:
                    stalled = 0
                if stalled >= _STALL_STEPS:
                    return success, {
                        "steps": steps,
                        "threshold_mm": threshold_mm,
                        "stop": "no_progress",
                        "distance_mm": distance,
                        **align_meta,
                    }
        return "timeout", {"steps": steps, "threshold_mm": threshold_mm, **align_meta}

    def _align_deadline(self, deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= _DRIVE_RESERVE_SEC:
            return time.monotonic() + min(2.0, max(0.8, remaining * 0.25))
        return min(deadline - _DRIVE_RESERVE_SEC, time.monotonic() + _ALIGN_MAX_SEC)

    async def _straight_until_target(
        self,
        call: ToolCall,
        owner: str,
        *,
        deadline: float,
        speed: int,
    ) -> tuple[str, dict[str, Any]]:
        target = str(call.arguments.get("target") or "").strip()
        if not target:
            return "failed", {"reason": "target_required"}
        visible, clear, evidence = await self._target_view_state(target)
        if not visible:
            return "target_not_in_view", {"target": target, "steps": 0, "evidence": evidence}
        align_status, align_steps, evidence = await self._align_target(
            call,
            owner,
            target,
            deadline=deadline,
            speed=min(speed, 60),
            seed=evidence,
        )
        if align_status == "lost":
            return "target_lost", {
                "target": target,
                "steps": 0,
                "align": align_status,
                "align_steps": align_steps,
                "evidence": evidence,
            }
        if align_status == "failed":
            return "failed", {
                "target": target,
                "align": align_status,
                "align_steps": align_steps,
                "evidence": evidence,
            }
        if _strict_bool(evidence.get("clear")):
            return "already_clear", {
                "target": target,
                "steps": 0,
                "align_steps": align_steps,
                "evidence": evidence,
            }
        await self._apply_search_look(call, owner)
        steps = 0
        recenter_rounds = 0
        last_evidence = evidence
        trail: list[dict[str, Any]] = []
        look_every = _look_every_from_evidence(last_evidence)
        while time.monotonic() < deadline:
            error = _align_error_from_evidence(last_evidence)
            # 纠偏轮数必须有上限：转不进死区时也要往前走，否则会原地对准到超时。
            if abs(error) > _ALIGN_RECENTER and recenter_rounds < _ALIGN_MAX_RECENTER_ROUNDS:
                recenter_rounds += 1
                recenter, extra, last_evidence = await self._align_target(
                    call,
                    owner,
                    target,
                    deadline=deadline,
                    speed=min(speed, 60),
                    seed=last_evidence,
                )
                align_steps += extra
                look_every = _look_every_from_evidence(last_evidence)
                if recenter == "lost":
                    return "target_lost", {
                        "target": target,
                        "steps": steps,
                        "align_steps": align_steps,
                        "recenter_rounds": recenter_rounds,
                        "evidence": last_evidence,
                        "scan_trail": trail,
                    }
                if _strict_bool(last_evidence.get("clear")):
                    return "target_clear", {
                        "target": target,
                        "steps": steps,
                        "align_steps": align_steps,
                        "recenter_rounds": recenter_rounds,
                        "evidence": last_evidence,
                        "scan_trail": trail,
                    }
                continue
            distance = self._state.fresh_front_distance()
            if distance is None:
                distance = await self._refresh_distance(call, owner)
            if distance is not None and distance <= self._state.soft_stop_distance_mm:
                return await self._approach_stop_outcome(
                    target,
                    steps=steps,
                    align_steps=align_steps,
                    last_evidence=last_evidence,
                    trail=trail,
                    stop="soft_stop",
                )
            result = await self._motion_step(
                call,
                owner,
                action="forward",
                speed=speed,
                stop_distance_mm=self._state.soft_stop_distance_mm,
            )
            steps += 1
            if result.status != "completed":
                return "failed", {
                    "target": target,
                    "steps": steps,
                    "align_steps": align_steps,
                    "step_error": result.error,
                    "scan_trail": trail,
                }
            if steps % look_every != 0 and not result.details.get("obstacle_stopped"):
                continue
            visible, clear, last_evidence = await self._midcourse_view(target)
            look_every = _look_every_from_evidence(last_evidence)
            trail.append({
                "step": steps,
                "visible": visible,
                "clear": clear,
                "confidence": _parse_confidence(last_evidence.get("confidence")),
                "source": str(last_evidence.get("source") or ""),
                "offset": _evidence_offset(last_evidence),
            })
            if not visible:
                return "target_lost", {
                    "target": target,
                    "steps": steps,
                    "align_steps": align_steps,
                    "recenter_rounds": recenter_rounds,
                    "evidence": last_evidence,
                    "scan_trail": trail,
                }
            if clear:
                return "target_clear", {
                    "target": target,
                    "steps": steps,
                    "align_steps": align_steps,
                    "evidence": last_evidence,
                    "scan_trail": trail,
                }
            if result.details.get("obstacle_stopped"):
                return await self._approach_stop_outcome(
                    target,
                    steps=steps,
                    align_steps=align_steps,
                    last_evidence=last_evidence,
                    trail=trail,
                    stop="obstacle_stopped",
                )
        return "timeout", {
            "target": target,
            "steps": steps,
            "align_steps": align_steps,
            "recenter_rounds": recenter_rounds,
            "scan_trail": trail,
        }

    async def _rotate_by_degrees(
        self,
        call: ToolCall,
        owner: str,
        *,
        degrees: float,
        forward: str,
        backward: str,
        speed: int,
        deadline: float,
    ) -> tuple[bool, int, float, str]:
        """Turn a signed angle (positive = the scan direction).

        Uses phone IMU yaw when fresh; otherwise falls back to timed chunks.
        Returns the degrees actually applied so an unsuccessful confirmation can
        be undone instead of assuming a fixed number of reverse steps.
        """

        action = forward if degrees >= 0 else backward
        sign = 1.0 if degrees >= 0 else -1.0
        remaining = abs(float(degrees))
        used = 0
        applied = 0.0
        start_yaw = self._fresh_yaw()
        while remaining >= _ROTATE_MIN_TRIM_DEG:
            if time.monotonic() >= deadline:
                return False, used, sign * applied, "deadline"
            if start_yaw is not None:
                chunk = min(remaining, _ROTATE_STEP_DEG)
                result = await self._motion_step(
                    call,
                    owner,
                    action=action,
                    speed=speed,
                    duration_ms=_yaw_hold_ms(chunk),
                    until_yaw_delta_deg=chunk,
                )
            else:
                chunk = min(remaining, _ROTATE_FALLBACK_CHUNK_DEG)
                result = await self._motion_step(
                    call,
                    owner,
                    action=action,
                    speed=speed,
                    duration_ms=_rotate_duration_ms(chunk),
                )
            used += 1
            if result.status != "completed":
                return False, used, sign * applied, result.error or "motion_failed"
            now_yaw = self._fresh_yaw()
            if start_yaw is not None and now_yaw is not None:
                applied = abs(wrap_deg(now_yaw - start_yaw))
                remaining = abs(float(degrees)) - applied
            else:
                applied += chunk
                remaining -= chunk
            if used >= 8:
                break
        return True, used, sign * applied, ""

    async def _settle_on_target(
        self,
        call: ToolCall,
        owner: str,
        target: str,
        *,
        deadline: float,
        speed: int,
        steps: int,
        corrections: int,
        seed: dict[str, Any],
        trail: list[dict[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        align_status, align_steps, evidence = await self._align_target(
            call,
            owner,
            target,
            deadline=deadline,
            speed=speed,
            seed=seed,
        )
        details = {
            **self._scan_details(target, steps, trail, corrections),
            "align": align_status,
            "align_steps": align_steps,
            "evidence": evidence,
        }
        return "target_lost" if align_status == "lost" else "target_seen", details

    @staticmethod
    def _scan_details(
        target: str,
        steps: int,
        trail: list[dict[str, Any]],
        corrections: int = 0,
    ) -> dict[str, Any]:
        details: dict[str, Any] = {"target": target, "steps": steps}
        if corrections:
            details["correction_steps"] = corrections
        if trail:
            details["scan_trail"] = list(trail)
            details["best_probe"] = max(
                trail,
                key=lambda probe: _parse_confidence(probe.get("confidence")),
            )
        return details

    def _scan_interrupted(
        self,
        target: str,
        steps: int,
        trail: list[dict[str, Any]],
        corrections: int,
        error: str,
    ) -> tuple[str, dict[str, Any]]:
        details = self._scan_details(target, steps, trail, corrections)
        if error == "deadline":
            return "timeout", details
        return "failed", {**details, "step_error": error}

    async def _execute_motion_plan(
        self,
        call: ToolCall,
        owner: str,
        plan,
        *,
        deadline: float,
        speed: int,
    ) -> tuple[str, dict[str, Any]]:
        details: dict[str, Any] = {"plan": plan.as_dict(), "executed": []}
        for step in plan.actions():
            if time.monotonic() >= deadline:
                return "timeout", details
            action = str(step.get("action") or "")
            if action in {"backward", "forward"}:
                remaining = float(step.get("meters") or 0.0)
                while remaining >= 0.08 and time.monotonic() < deadline:
                    chunk = min(remaining, 0.35)
                    result = await self._motion_step(
                        call,
                        owner,
                        action=action,
                        speed=speed,
                        duration_ms=_drive_ms_for_m(chunk, speed),
                    )
                    details["executed"].append({"action": action, "status": result.status})
                    if result.status != "completed":
                        return "failed", {**details, "step_error": result.error}
                    if action == "forward" and result.details.get("obstacle_stopped"):
                        self._remember_hit("plan_blocked")
                        return "blocked", details
                    remaining -= chunk
                continue
            if action in {"rotate_left", "rotate_right"}:
                degrees = float(step.get("degrees") or 0.0)
                if action == "rotate_right":
                    degrees = -abs(degrees)
                else:
                    degrees = abs(degrees)
                moved, used, applied, error = await self._rotate_by_degrees(
                    call,
                    owner,
                    degrees=degrees,
                    forward="rotate_left",
                    backward="rotate_right",
                    speed=speed,
                    deadline=deadline,
                )
                details["executed"].append(
                    {"action": action, "used": used, "applied_deg": round(applied, 1)}
                )
                if not moved:
                    return "failed", {**details, "step_error": error}
        details["pose"] = self._state.pose_snapshot().as_brain_dict()
        return "completed", details

    async def _obstacle_get_around(
        self,
        call: ToolCall,
        owner: str,
        *,
        deadline: float,
        speed: int,
    ) -> tuple[str, dict[str, Any]]:
        distance = await self._refresh_distance(call, owner)
        sonar_blocked = distance is not None and distance <= _OBSTACLE_FRONT_MM
        path_evidence: dict[str, Any] = {}
        if not sonar_blocked:
            vision_blocked, path_evidence = await self._vision_forward_path()
            if not vision_blocked:
                payload = {
                    "distance_mm": distance,
                    "front_threshold_mm": _OBSTACLE_FRONT_MM,
                    "evidence": path_evidence,
                }
                if distance is None:
                    return "ultrasonic_invalid", payload
                return "no_front_obstacle", payload
        direction = str(call.arguments.get("direction") or "").strip().lower()
        if direction not in {"left", "right"}:
            return "failed", {"reason": "direction_must_be_left_or_right"}
        max_steps = _bounded_int(
            call.arguments.get("max_steps"),
            _OBSTACLE_MAX_STEPS_DEFAULT,
            1,
            12,
        )
        follow_target = str(call.arguments.get("target") or "").strip()
        pose_plan_meta: dict[str, Any] = {}
        if self._state.last_hit is not None:
            plan = plan_return_route(
                hit=self._state.last_hit,
                current=self._state.pose_snapshot(),
            )
            plan_status, pose_plan_meta = await self._execute_motion_plan(
                call,
                owner,
                plan,
                deadline=deadline,
                speed=speed,
            )
            distance = await self._refresh_distance(call, owner)
            if plan_status == "completed" and (
                distance is None or distance > _OBSTACLE_OPEN_MM
            ):
                acquired: dict[str, Any] = {}
                if follow_target:
                    acquired = await self._reacquire_after_strafe(
                        call,
                        owner,
                        follow_target,
                        deadline=deadline,
                        speed=speed,
                    )
                return "path_clear", {
                    "direction": direction,
                    "steps": 0,
                    "distance_mm": distance,
                    "open_threshold_mm": _OBSTACLE_OPEN_MM,
                    "front_threshold_mm": _OBSTACLE_FRONT_MM,
                    "motion_plan": pose_plan_meta,
                    "evidence": path_evidence or {"source": "pose_plan"},
                    **acquired,
                }
        confirms = 0
        clearance_steps = 0
        for step in range(1, max_steps + 1):
            if time.monotonic() >= deadline:
                return "timeout", {"direction": direction, "steps": step - 1}
            result = await self._motion_step(
                call,
                owner,
                action=direction,
                speed=speed,
                duration_ms=_OBSTACLE_STEP_DURATION_MS,
            )
            if result.status != "completed":
                return "failed", {"direction": direction, "steps": step, "step_error": result.error}
            await asyncio.sleep(_OBSTACLE_SETTLE_SEC)
            distance = await self._refresh_distance(call, owner)
            if distance is not None and distance > _OBSTACLE_OPEN_MM:
                confirms += 1
            else:
                confirms = 0
            if confirms < _OBSTACLE_CLEAR_CONFIRMS:
                continue
            remaining_ms = _strafe_ms_for_mm(_OBSTACLE_CLEARANCE_MM, speed)
            while remaining_ms > 0 and time.monotonic() < deadline:
                chunk = min(_OBSTACLE_STEP_DURATION_MS, remaining_ms)
                extra = await self._motion_step(
                    call,
                    owner,
                    action=direction,
                    speed=speed,
                    duration_ms=chunk,
                )
                if extra.status != "completed":
                    break
                clearance_steps += 1
                remaining_ms -= chunk
                await asyncio.sleep(_OBSTACLE_SETTLE_SEC)
                distance = await self._refresh_distance(call, owner)
            acquired: dict[str, Any] = {}
            if follow_target:
                acquired = await self._reacquire_after_strafe(
                    call,
                    owner,
                    follow_target,
                    deadline=deadline,
                    speed=speed,
                )
            return "path_clear", {
                "direction": direction,
                "steps": step,
                "distance_mm": distance,
                "open_threshold_mm": _OBSTACLE_OPEN_MM,
                "clearance_mm": _OBSTACLE_CLEARANCE_MM,
                "clearance_steps": clearance_steps,
                "front_threshold_mm": _OBSTACLE_FRONT_MM,
                "evidence": path_evidence or {"source": "ultrasonic"},
                **({"motion_plan": pose_plan_meta} if pose_plan_meta else {}),
                **acquired,
            }
        return "blocked", {
            "direction": direction,
            "steps": max_steps,
            **({"motion_plan": pose_plan_meta} if pose_plan_meta else {}),
        }

    async def _follow_person(
        self,
        call: ToolCall,
        owner: str,
        *,
        deadline: float,
        speed: int,
    ) -> tuple[str, dict[str, Any]]:
        target = str(call.arguments.get("target") or "").strip()
        if not target:
            return "failed", {"reason": "target_required"}
        visible, _clear, evidence = await self._target_view_state(target)
        if not visible:
            return "target_not_in_view", {"target": target, "steps": 0, "evidence": evidence}
        steps = 0
        align_steps = 0
        trail: list[dict[str, Any]] = []
        last_evidence = evidence
        while time.monotonic() < deadline:
            align_status, extra, last_evidence = await self._align_target(
                call,
                owner,
                target,
                deadline=deadline,
                speed=speed,
                seed=last_evidence,
                confirm_lost=False,
            )
            align_steps += extra
            if align_status == "lost":
                return "target_lost", {
                    "target": target,
                    "steps": steps,
                    "align_steps": align_steps,
                    "evidence": last_evidence,
                    "scan_trail": trail,
                }
            if align_status == "failed":
                return "failed", {
                    "target": target,
                    "steps": steps,
                    "align_steps": align_steps,
                    "evidence": last_evidence,
                }
            distance = self._state.fresh_front_distance()
            if distance is None:
                distance = await self._refresh_distance(call, owner)
            if distance is not None and distance <= self._state.soft_stop_distance_mm:
                return "following_standoff", {
                    "target": target,
                    "steps": steps,
                    "align_steps": align_steps,
                    "distance_mm": distance,
                    "evidence": last_evidence,
                    "scan_trail": trail,
                }
            result = await self._motion_step(
                call,
                owner,
                action="forward",
                speed=speed,
                stop_distance_mm=self._state.soft_stop_distance_mm,
            )
            steps += 1
            if result.status != "completed":
                return "failed", {
                    "target": target,
                    "steps": steps,
                    "step_error": result.error,
                    "scan_trail": trail,
                }
            visible, _clear, last_evidence = await self._midcourse_view(target)
            trail.append({
                "step": steps,
                "visible": visible,
                "confidence": _parse_confidence(last_evidence.get("confidence")),
                "source": str(last_evidence.get("source") or ""),
                "offset": _evidence_offset(last_evidence),
            })
            if not visible:
                return "target_lost", {
                    "target": target,
                    "steps": steps,
                    "align_steps": align_steps,
                    "evidence": last_evidence,
                    "scan_trail": trail,
                }
        return "timeout", {
            "target": target,
            "steps": steps,
            "align_steps": align_steps,
            "scan_trail": trail,
            "evidence": last_evidence,
        }

    async def _approach_stop_outcome(
        self,
        target: str,
        *,
        steps: int,
        align_steps: int,
        last_evidence: dict[str, Any],
        trail: list[dict[str, Any]],
        stop: str,
    ) -> tuple[str, dict[str, Any]]:
        if stop == "obstacle_stopped":
            self._remember_hit(stop)
        visible, clear, evidence = await self._target_view_state(target)
        details = {
            "target": target,
            "steps": steps,
            "align_steps": align_steps,
            "stop": stop,
            "evidence": evidence,
            "scan_trail": trail,
        }
        if not visible:
            return "blocked_other", details
        if clear:
            return "target_clear", details
        return "approached_unclear", details

    async def _midcourse_view(self, target: str) -> tuple[bool, bool, dict[str, Any]]:
        identity = self._identity_view_state(target)
        if identity is not None:
            return identity
        return await self._confirm_target_view_state(target)

    async def _apply_search_look(self, call: ToolCall, owner: str) -> dict[str, Any]:
        look = str(call.arguments.get("look") or "keep").strip().lower()
        if look not in {"up", "down"}:
            return {}
        result = await self._perform(
            call,
            owner,
            name="wonderbot_servo",
            arguments={"direction": look},
        )
        return {"look": look, "look_status": result.status}

    async def _reacquire_after_strafe(
        self,
        call: ToolCall,
        owner: str,
        target: str,
        *,
        deadline: float,
        speed: int,
    ) -> dict[str, Any]:
        visible, _clear, evidence = await self._target_view_state(target)
        if not visible:
            return {"target": target, "target_reacquired": False, "evidence": evidence}
        align_status, align_steps, evidence = await self._align_target(
            call,
            owner,
            target,
            deadline=deadline,
            speed=speed,
            seed=evidence,
            confirm_lost=False,
        )
        return {
            "target": target,
            "target_reacquired": align_status != "lost",
            "align": align_status,
            "align_steps": align_steps,
            "evidence": evidence,
        }

    def _reset_budget(self) -> None:
        self._vl_calls = 0
        self._vl_time_ms = 0.0
        self._motion_time_ms = 0.0

    def _budget_details(self) -> dict[str, Any]:
        return {
            "vl_calls": self._vl_calls,
            "vl_time_ms": round(self._vl_time_ms),
            "motion_time_ms": round(self._motion_time_ms),
        }

    async def _await_vl_gap(self) -> None:
        remaining = self._last_vl_at + _VISION_MIN_GAP_SEC - time.monotonic()
        if remaining > 0:
            await asyncio.sleep(remaining)

    def _note_vl(self, started: float) -> None:
        self._vl_calls += 1
        self._vl_time_ms += (time.monotonic() - started) * 1000
        self._last_vl_at = time.monotonic()

    def _publish_vl_overlay(
        self,
        target: str,
        evidence: dict[str, Any],
        *,
        source: str = "vl",
    ) -> None:
        """Push the latest VL box onto the live camera overlay for debugging."""

        payload = evidence if isinstance(evidence, dict) else {}
        box = payload.get("bbox")
        jpeg = payload.pop("vl_jpeg", None) if isinstance(payload, dict) else None
        extra_jpegs = (payload.pop("vl_scan_jpegs", None) or []) if isinstance(payload, dict) else []
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            return
        media_id = _store_vl_jpeg(jpeg if isinstance(jpeg, (bytes, bytearray)) else None)
        scan_media_ids = []
        if isinstance(extra_jpegs, (list, tuple)):
            for item in extra_jpegs:
                stored = _store_vl_jpeg(item if isinstance(item, (bytes, bytearray)) else None)
                if stored:
                    scan_media_ids.append(stored)
        emit_event(
            "wonderbot",
            "vl_overlay",
            {
                "target": target,
                "bbox": [round(float(item), 4) for item in box[:4]],
                "bbox_1000": [
                    int(round(float(item) * _QWEN_BBOX_SCALE))
                    for item in box[:4]
                ],
                "coord_space": "qwen_1000",
                "image_size": list(payload.get("image_size") or []),
                "media_id": media_id,
                "scan_media_ids": scan_media_ids,
                "aim_x": _ALIGN_AIM_X,
                "offset": _evidence_offset(payload),
                "pitch": _evidence_pitch(payload),
                "visible": bool(payload.get("visible", True)),
                "clear": _strict_bool(payload.get("clear")),
                "confidence": _parse_confidence(payload.get("confidence")),
                "source": str(payload.get("source") or source),
                "reason": str(payload.get("reason") or "")[:80],
            },
            observer=self._observer,
        )

    async def _align_target(
        self,
        call: ToolCall,
        owner: str,
        target: str,
        *,
        deadline: float,
        speed: int,
        max_steps: int = 3,
        seed: dict[str, Any] | None = None,
        confirm_lost: bool = True,
    ) -> tuple[str, int, dict[str, Any]]:
        last_evidence: dict[str, Any] | None = seed
        pitch_steps = 0
        for step in range(max_steps + 1):
            if time.monotonic() >= deadline:
                return "partial" if last_evidence else "timeout", step, last_evidence or {}
            if last_evidence is None:
                remaining = deadline - time.monotonic()
                if remaining < 1.2:
                    return "partial" if last_evidence else "timeout", step, last_evidence or {}
                if confirm_lost:
                    visible, _clear, last_evidence = await self._confirm_target_view_state(target)
                else:
                    visible, _clear, last_evidence = await self._target_view_state(
                        target,
                        timeout_sec=remaining,
                    )
                if not visible:
                    return "lost", step, last_evidence
            error = _align_error_from_evidence(last_evidence)
            if abs(error) <= _ALIGN_DEADZONE:
                pitch = _evidence_pitch(last_evidence)
                if abs(pitch) <= _ALIGN_PITCH_DEADZONE or pitch_steps >= _ALIGN_MAX_PITCH_STEPS:
                    return "aligned", step, last_evidence
                if step == max_steps:
                    return "aligned", step, last_evidence
                pitch_steps += 1
                if not await self._tilt_towards(call, owner, pitch):
                    return "aligned", step, last_evidence
                last_evidence = None
                continue
            if step == max_steps:
                return "partial", step, last_evidence
            result = await self._motion_step(
                call,
                owner,
                action="rotate_right" if error > 0 else "rotate_left",
                speed=speed,
                duration_ms=_align_duration_ms(error),
            )
            if result.status != "completed":
                return "failed", step + 1, {
                    **last_evidence,
                    "step_error": result.error,
                }
            last_evidence = None
        return "partial", max_steps, last_evidence or {}

    async def _tilt_towards(self, call: ToolCall, owner: str, pitch: float) -> bool:
        """Nudge the phone mount so the target moves towards the vertical centre."""

        units = int(
            max(
                _ALIGN_SERVO_MIN_UNITS,
                min(_ALIGN_SERVO_MAX_UNITS, round(abs(pitch) * _ALIGN_SERVO_UNITS_PER_FRAME)),
            )
        )
        # 画面 y 向下增大：目标在下方（pitch>0）要把支架往下压。
        angle = int(self._state.servo_angle) + (-units if pitch > 0 else units)
        angle = max(SERVO_MIN_ANGLE, min(SERVO_MAX_ANGLE, angle))
        if angle == int(self._state.servo_angle):
            return False
        result = await self._perform(
            call,
            owner,
            name="wonderbot_servo",
            arguments={"angle": angle},
        )
        return result.status == "completed"

    async def _center_latest_face(self) -> None:
        annotation = self._face_annotation or {}
        if self._has_active_mission() or self._control.exclusive_owner:
            return
        image_size = annotation.get("image_size") or []
        faces = annotation.get("faces") or []
        if len(image_size) < 2 or not isinstance(faces, list) or not faces:
            return
        face = self._select_face(faces)
        bbox = face.get("bbox") if isinstance(face, dict) else None
        if not isinstance(bbox, list) or len(bbox) < 4:
            return
        width, height = float(image_size[0]), float(image_size[1])
        if width <= 0 or height <= 0:
            return
        dx = _align_error((((float(bbox[0]) + float(bbox[2])) / 2.0) - width / 2.0) / width)
        dy = (((float(bbox[1]) + float(bbox[3])) / 2.0) - height / 2.0) / height
        call = ToolCall(
            call_id=f"face_{uuid4().hex[:10]}",
            session_id=str(annotation.get("session_id") or "default"),
            name="wonderbot_motion",
            arguments={},
            timestamp_ms=_now_ms(),
        )
        result: ToolResult | None = None
        if abs(dx) > 0.10:
            result = await self._motion_step(
                call,
                "",
                action="rotate_right" if dx > 0 else "rotate_left",
                speed=35,
                duration_ms=_align_duration_ms(dx),
            )
        elif abs(dy) > _FACE_PITCH_DEADZONE:
            delta = -_FACE_SERVO_STEP_DEG if dy > 0 else _FACE_SERVO_STEP_DEG
            angle = max(
                SERVO_MIN_ANGLE,
                min(SERVO_MAX_ANGLE, int(self._state.servo_angle) + delta),
            )
            if angle != int(self._state.servo_angle):
                result = await self._perform(
                    call,
                    "",
                    name="wonderbot_servo",
                    arguments={"angle": angle},
                )
        if result is not None and result.status == "completed":
            self._face_last_action_at = time.monotonic()

    def _select_face(self, faces: list[Any]) -> dict[str, Any]:
        candidates = [face for face in faces if isinstance(face, dict)]
        target = self._face_target
        if target != "auto":
            for face in candidates:
                if target in {
                    str(face.get("person_id") or ""),
                    str(face.get("track_id") or ""),
                }:
                    return face
        return max(
            candidates,
            key=lambda face: _bbox_area(face.get("bbox")),
            default={},
        )

    async def _confirm_target_view_state(
        self,
        target: str,
    ) -> tuple[bool, bool, dict[str, Any]]:
        """Require two misses before declaring a tracked target lost."""

        visible, clear, evidence = await self._target_view_state(target)
        if visible:
            return visible, clear, evidence
        # 一只手挡过去或一帧运动模糊不该打掉整个技能，等下一帧再确认。
        await asyncio.sleep(_LOST_RECHECK_SEC)
        visible, clear, recheck = await self._target_view_state(target)
        return visible, clear, {**recheck, "first_look": evidence.get("source", ""), "recheck": True}

    async def _target_visible(self, target: str) -> tuple[bool, dict[str, Any]]:
        visible, _clear, evidence = await self._target_view_state(target)
        return visible, evidence

    async def _target_view_state(
        self,
        target: str,
        *,
        timeout_sec: float | None = None,
    ) -> tuple[bool, bool, dict[str, Any]]:
        await self._await_settled_frame()
        identity = self._identity_view_state(target)
        if identity is not None:
            visible, clear, evidence = identity
            evidence["visible"] = visible
            evidence["clear"] = clear
            self._publish_vl_overlay(target, evidence)
            return visible, clear, evidence
        visible, clear, evidence = await self._vision_locate(
            target,
            timeout_sec=timeout_sec,
        )
        evidence["visible"] = visible
        evidence["clear"] = clear
        self._publish_vl_overlay(target, evidence)
        return visible, clear, evidence

    def _identity_view_state(
        self,
        target: str,
    ) -> tuple[bool, bool, dict[str, Any]] | None:
        """Resolve the target from face identities, or None when no usable match."""

        # 动过之后的标注若还没刷新，bbox 属于上一个姿态，offset 会把方向指反。
        if self._face_annotation_at <= self._view_changed_at:
            return None
        annotation = self._face_annotation or {}
        normalized = target.casefold()
        if not normalized:
            return None
        image_size = annotation.get("image_size") or []
        for face in annotation.get("faces") or []:
            if not isinstance(face, dict):
                continue
            labels = " ".join(
                str(face.get(key) or "")
                for key in ("person_id", "display_name", "track_id")
            ).casefold()
            if normalized in labels:
                clear = _face_is_clear(face.get("bbox"), image_size)
                box = _normalize_pixel_bbox(face.get("bbox"), image_size)
                metrics = _bbox_metrics(box)
                return True, clear, {
                    "source": "face_identity",
                    "label": labels,
                    "clear": clear,
                    "confidence": 1.0,
                    **metrics,
                    "bbox_height_ratio": metrics.get(
                        "height_ratio",
                        _bbox_height_ratio(face.get("bbox"), image_size),
                    ),
                }
        return None

    def _schedule_park_for_goal(self) -> None:
        if self._servo_parked_for_goal or self._control.exclusive_owner:
            return
        self._servo_parked_for_goal = True
        if self._face_task is not None and not self._face_task.done():
            self._face_task.cancel()
        self._face_task = asyncio.create_task(
            self._park_servo_lowest(),
            name="wonderbot-face-park-for-goal",
        )
        self._face_task.add_done_callback(self._consume_task)

    async def _park_servo_lowest(
        self,
        parent: ToolCall | None = None,
        *,
        owner: str = "",
    ) -> None:
        if self._state.servo_angle <= SERVO_MIN_ANGLE:
            return
        if self._control.exclusive_owner and self._control.exclusive_owner != owner:
            return
        call = parent or ToolCall(
            call_id=f"servo_park_{uuid4().hex[:8]}",
            session_id="default",
            name="wonderbot_servo",
            arguments={"angle": SERVO_MIN_ANGLE},
            timestamp_ms=_now_ms(),
        )
        await self._perform(
            call,
            owner,
            name="wonderbot_servo",
            arguments={"angle": SERVO_MIN_ANGLE},
        )

    async def _vision_contact(
        self,
        target: str = "",
        *,
        timeout_sec: float | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        if self._llm_client is None or self._frame_provider is None:
            return False, {"source": "unavailable"}
        await self._await_settled_frame()
        await self._await_vl_gap()
        jpeg = self._frame_provider()
        if not jpeg:
            return False, {"source": "no_frame"}
        compact = _jpeg_downscale(jpeg, _SCAN_JPEG_MAX_EDGE)
        data_url = "data:image/jpeg;base64," + base64.b64encode(compact).decode("ascii")
        subject = f"目标“{target}”" if target else "前方物体"
        messages = [
            {
                "role": "system",
                "content": (
                    "你是机器人接触判定器。只判断当前图片，不推测。"
                    "输出严格 JSON："
                    "{\"contact\":true或false,\"confidence\":0到1,\"reason\":\"短语\"}。"
                    "contact 表示车头已经接触或几乎贴上前方物体，中间几乎没有空隙。"
                    "只是靠近、尚未贴上时 contact 为 false。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {
                        "type": "text",
                        "text": (
                            f"判断车头是否已经接触或几乎贴上{subject}。"
                            "推到旁边其它物体上而不是该目标时，contact 为 false。"
                        ),
                    },
                ],
            },
        ]
        chat = getattr(self._llm_client, "chat", None)
        if not callable(chat):
            return False, {"source": "unavailable"}
        started = time.monotonic()
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": _VISION_MAX_TOKENS,
        }
        try:
            parameters = inspect.signature(chat).parameters
            if "thinking" in parameters:
                kwargs["thinking"] = False
            vision_timeout = _COLLISION_VL_TIMEOUT_SEC
            if timeout_sec is not None:
                vision_timeout = max(1.0, min(_COLLISION_VL_TIMEOUT_SEC, float(timeout_sec)))
            response = await asyncio.wait_for(chat(**kwargs), timeout=vision_timeout)
            text = str(getattr(response, "text", "") or "").strip()
            payload = _json_object(text)
            if not payload:
                return False, {"source": "vl_unparsed", "raw_text": text[:200]}
            contact = (
                _strict_bool(payload.get("contact"))
                and _parse_confidence(payload.get("confidence")) >= _VISION_MIN_CONFIDENCE
            )
            return contact, {"source": "vl", **payload, "contact": contact}
        except Exception as exc:
            return False, {"source": "vl_error", "error": str(exc)[:160]}
        finally:
            self._note_vl(started)

    async def _vision_locate(
        self,
        target: str,
        *,
        timeout_sec: float | None = None,
    ) -> tuple[bool, bool, dict[str, Any]]:
        """Ask the VL model for a bounding box and derive the geometry ourselves.

        A box gives a measurable centre, size and edge truncation; the model's own
        guess at a horizontal offset has no such geometric constraint. Large
        nearby objects get a second pass on a cropped patch so the centre is
        the object, not the table around it.
        """

        if self._llm_client is None or self._frame_provider is None:
            return False, False, {"source": "unavailable"}
        await self._await_settled_frame()
        await self._await_vl_gap()
        jpeg = self._frame_provider()
        if not jpeg:
            return False, False, {"source": "no_frame"}
        compact = _jpeg_downscale(jpeg, _SCAN_JPEG_MAX_EDGE)
        vision_timeout = _VISION_TIMEOUT_SEC
        if timeout_sec is not None:
            vision_timeout = max(1.0, min(_VISION_TIMEOUT_SEC, float(timeout_sec)))
        deadline = time.monotonic() + vision_timeout
        visible, clear, evidence, box = await self._vision_bbox_from_jpeg(
            compact,
            target,
            timeout_sec=max(1.0, deadline - time.monotonic()),
            tight=False,
        )
        evidence = {**evidence, "vl_jpeg": compact}
        if not visible or box is None:
            return visible, clear, evidence
        remaining = deadline - time.monotonic()
        window = _padded_crop_window(box)
        crop_area = (window[2] - window[0]) * (window[3] - window[1])
        if remaining < _LOCATE_REFINE_MIN_SEC or crop_area >= _LOCATE_REFINE_MAX_CROP_AREA:
            return visible, clear, evidence
        crop = _jpeg_crop_window(compact, window)
        if not crop:
            return visible, clear, evidence
        await self._await_vl_gap()
        refine_visible, refine_clear, refine, local_box = await self._vision_bbox_from_jpeg(
            crop,
            target,
            timeout_sec=max(1.0, deadline - time.monotonic()),
            tight=True,
        )
        if not refine_visible or local_box is None:
            evidence["refine"] = "kept_coarse"
            return visible, clear, evidence
        mapped = _map_local_box_to_frame(local_box, window)
        mapped_box = _parse_bbox(mapped, None)
        if mapped_box is None:
            evidence["refine"] = "map_rejected"
            return visible, clear, evidence
        metrics = _bbox_metrics(mapped_box)
        refined_clear = refine_clear or (
            metrics["area_ratio"] >= _CLEAR_AREA_RATIO
            or metrics["height_ratio"] >= _CLEAR_HEIGHT_RATIO
        )
        evidence = {
            "source": "vl",
            "confidence": refine.get("confidence", evidence.get("confidence")),
            "reason": str(refine.get("reason") or evidence.get("reason") or "")[:80],
            "visible": True,
            "clear": refined_clear,
            "refine": "applied",
            "image_size": list(_jpeg_size(compact) or evidence.get("image_size") or []),
            "vl_jpeg": compact,
            **metrics,
        }
        return True, refined_clear, evidence

    async def _vision_bbox_from_jpeg(
        self,
        jpeg: bytes,
        target: str,
        *,
        timeout_sec: float,
        tight: bool,
    ) -> tuple[bool, bool, dict[str, Any], tuple[float, float, float, float] | None]:
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        tight_hint = (
            "这是从整图裁出的特写。框必须紧贴指定目标的可见边缘，"
            "不要把桌面、缝、相邻物体或背景框进去。"
            if tight
            else (
                "框必须紧贴指定目标本身，不要把旁边的桌子、纸箱、地面或其他物体框进去。"
                "目标被画面边缘截断时，只框可见的那部分，不要外推到画面外。"
            )
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是机器人视觉定位器。只判断当前图片，不推测。"
                    "输出严格 JSON："
                    "{\"visible\":true或false,\"clear\":true或false,"
                    "\"bbox\":[x1,y1,x2,y2],\"confidence\":0到1,\"reason\":\"短语\"}。"
                    f"{_QWEN_BBOX_RULES}"
                    f"{tight_hint}"
                    "visible 表示目标出现在画面中，哪怕很小、很远、模糊。"
                    "clear 表示目标已经足够近、足够大，细节可辨，不需要再走近。"
                    "看不见时 visible 和 clear 都为 false，bbox 为 [0,0,0,0]。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {
                        "type": "text",
                        "text": (
                            f"框出目标物体或人物“{target}”。"
                            "画面里有多个相似物体时，只框最完整、最可能是该目标的那一个。"
                        ),
                    },
                ],
            },
        ]
        chat = getattr(self._llm_client, "chat", None)
        if not callable(chat):
            return False, False, {"source": "unavailable"}, None
        started = time.monotonic()
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": _VISION_MAX_TOKENS,
        }
        try:
            parameters = inspect.signature(chat).parameters
            if "thinking" in parameters:
                kwargs["thinking"] = False
            response = await asyncio.wait_for(
                chat(**kwargs),
                timeout=max(1.0, float(timeout_sec)),
            )
            text = str(getattr(response, "text", "") or "").strip()
            payload = _json_object(text)
            if not payload:
                return False, False, {"source": "vl_unparsed", "raw_text": text[:200]}, None
            box = _parse_bbox(payload.get("bbox"), _jpeg_size(jpeg))
            visible = (
                _strict_bool(payload.get("visible"))
                and _parse_confidence(payload.get("confidence")) >= _VISION_MIN_CONFIDENCE
                and box is not None
            )
            metrics = _bbox_metrics(box if visible else None)
            clear = visible and (
                _strict_bool(payload.get("clear"))
                or metrics["area_ratio"] >= _CLEAR_AREA_RATIO
                or metrics["height_ratio"] >= _CLEAR_HEIGHT_RATIO
            )
            evidence = {
                "source": "vl",
                "confidence": _parse_confidence(payload.get("confidence")),
                "reason": str(payload.get("reason") or "")[:80],
                "visible": visible,
                "clear": clear,
                "image_size": list(_jpeg_size(jpeg) or []),
                **metrics,
            }
            if box is None and _strict_bool(payload.get("visible")):
                evidence["bbox_rejected"] = True
            return visible, clear, evidence, box if visible else None
        except Exception as exc:
            return False, False, {"source": "vl_error", "error": str(exc)[:160]}, None
        finally:
            self._note_vl(started)

    async def _vision_forward_path(self) -> tuple[bool, dict[str, Any]]:
        """Judge whether the drive corridor in the current frame is occupied."""

        if self._llm_client is None or self._frame_provider is None:
            return False, {"source": "unavailable"}
        await self._await_settled_frame()
        await self._await_vl_gap()
        jpeg = self._frame_provider()
        if not jpeg:
            return False, {"source": "no_frame"}
        compact = _jpeg_downscale(jpeg, _SCAN_JPEG_MAX_EDGE)
        data_url = "data:image/jpeg;base64," + base64.b64encode(compact).decode("ascii")
        messages = [
            {
                "role": "system",
                "content": (
                    "你是机器人前进路径检查器。只判断当前图片，不推测。"
                    "输出严格 JSON："
                    "{\"blocked\":true或false,\"bbox\":[x1,y1,x2,y2],"
                    "\"confidence\":0到1,\"reason\":\"短语\"}。"
                    "bbox 使用 Qwen3-VL grounding 统一相对坐标 0 到 1000；"
                    "pixel_x=x/1000*该图宽，pixel_y=y/1000*该图高。"
                    "原点左上，x 向右、y 向下。"
                    "只框正前方路径上的物体，不要框左右两侧不会挡住直行的东西。"
                    "路径空着时 blocked 为 false，bbox 为 [0,0,0,0]。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {
                        "type": "text",
                        "text": (
                            "画面正前方（水平中心附近）直行会不会撞上物体？"
                            "有就框出那个挡路物体。"
                        ),
                    },
                ],
            },
        ]
        chat = getattr(self._llm_client, "chat", None)
        if not callable(chat):
            return False, {"source": "unavailable"}
        started = time.monotonic()
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": _VISION_MAX_TOKENS,
        }
        try:
            parameters = inspect.signature(chat).parameters
            if "thinking" in parameters:
                kwargs["thinking"] = False
            response = await asyncio.wait_for(chat(**kwargs), timeout=_VISION_TIMEOUT_SEC)
            text = str(getattr(response, "text", "") or "").strip()
            payload = _json_object(text)
            if not payload:
                return False, {"source": "vl_unparsed", "raw_text": text[:200]}
            box = _parse_bbox(payload.get("bbox"), _jpeg_size(compact))
            metrics = _bbox_metrics(box)
            on_path = _bbox_blocks_forward_path(box)
            confident = _parse_confidence(payload.get("confidence")) >= _VISION_MIN_CONFIDENCE
            blocked = on_path
            if (
                not blocked
                and box is None
                and _strict_bool(payload.get("blocked"))
                and confident
            ):
                blocked = True
            evidence = {
                "source": "vl_path",
                "blocked": blocked,
                "confidence": _parse_confidence(payload.get("confidence")),
                "reason": str(payload.get("reason") or "")[:80],
                "image_size": list(_jpeg_size(compact) or []),
                "vl_jpeg": compact,
                **metrics,
            }
            evidence["visible"] = blocked
            self._publish_vl_overlay("前进路径", evidence)
            return blocked, evidence
        except Exception as exc:
            return False, {"source": "vl_error", "error": str(exc)[:160]}
        finally:
            self._note_vl(started)

    async def _vision_pick_frame(self, target: str, frames: list[bytes]) -> dict[str, Any]:
        """Judge a whole rotation sweep in one call instead of one call per step."""

        chat = getattr(self._llm_client, "chat", None)
        if not frames or not callable(chat):
            return {"index": 0, "source": "unavailable"}
        await self._await_vl_gap()
        content: list[dict[str, Any]] = []
        sizes: list[tuple[int, int] | None] = []
        compact_frames: list[bytes] = []
        for order, jpeg in enumerate(frames, start=1):
            compact = _jpeg_downscale(jpeg, _SCAN_JPEG_MAX_EDGE)
            compact_frames.append(compact)
            sizes.append(_jpeg_size(compact))
            data_url = "data:image/jpeg;base64," + base64.b64encode(compact).decode("ascii")
            content.append({"type": "text", "text": f"第{order}张"})
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        content.append({
            "type": "text",
            "text": (
                f"以上是机器人原地旋转扫描时按先后顺序拍下的 {len(frames)} 张画面。"
                f"找出目标“{target}”出现得最完整、最清楚的那一张。"
            ),
        })
        messages = [
            {
                "role": "system",
                "content": (
                    "你是机器人视觉检索器。只依据给出的图片判断，不推测。"
                    "输出严格 JSON："
                    "{\"index\":整数,\"confidence\":0到1,\"bbox\":[x1,y1,x2,y2],\"reason\":\"短语\"}。"
                    "index 是目标出现得最清楚的那张图的序号，从 1 开始计数；"
                    "所有图里都没有目标时 index 为 0，bbox 为 [0,0,0,0]。"
                    "bbox 使用 Qwen3-VL grounding 统一相对坐标 0 到 1000；"
                    "pixel_x=x/1000*该图宽，pixel_y=y/1000*该图高。"
                    "框必须紧贴指定目标本身，不要把旁边的桌子、纸箱或背景框进去。"
                ),
            },
            {"role": "user", "content": content},
        ]
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": _VISION_MAX_TOKENS,
        }
        started = time.monotonic()
        try:
            parameters = inspect.signature(chat).parameters
            if "thinking" in parameters:
                kwargs["thinking"] = False
            response = await asyncio.wait_for(
                chat(**kwargs),
                timeout=_SCAN_VISION_TIMEOUT_SEC,
            )
            text = str(getattr(response, "text", "") or "").strip()
            payload = _json_object(text)
            if not payload:
                return {"index": 0, "source": "vl_unparsed", "raw_text": text[:200]}
            confidence = _parse_confidence(payload.get("confidence"))
            index = _bounded_int(payload.get("index"), 0, 0, len(frames))
            if index < 1:
                tier = "miss"
            elif confidence >= _VISION_MIN_CONFIDENCE:
                tier = "hard"
            elif confidence >= _VISION_SUSPECT_CONFIDENCE:
                tier = "suspect"
            else:
                tier = "miss"
            size = sizes[index - 1] if 1 <= index <= len(sizes) else None
            box = _parse_bbox(payload.get("bbox"), size)
            picked = {
                "index": 0 if tier == "miss" else index,
                "reported_index": index,
                "hit_tier": tier,
                "confidence": confidence,
                **_bbox_metrics(box),
                "reason": str(payload.get("reason") or "")[:80],
                "source": "vl_scan",
                "visible": tier != "miss",
                "image_size": list(size or []),
                "vl_jpeg": compact_frames[index - 1] if 1 <= index <= len(compact_frames) else None,
                "vl_scan_jpegs": compact_frames,
            }
            self._publish_vl_overlay(target, picked, source="vl_scan")
            return picked
        except Exception as exc:
            return {"index": 0, "source": "vl_error", "error": str(exc)[:160]}
        finally:
            self._note_vl(started)

    async def _refresh_distance(self, call: ToolCall, owner: str) -> int | None:
        await self._perform(
            call,
            owner,
            name="wonderbot_get_status",
            arguments={},
        )
        await asyncio.sleep(0.12)
        return self._state.fresh_front_distance()

    async def _settled_distance(
        self,
        call: ToolCall,
        owner: str,
        *,
        careful: bool = True,
    ) -> int | None:
        """Let the chassis settle, then take the nearer of two readings.

        Contact has to be decided from one careful measurement; nudging again to
        find out is what made the car bump the target over and over.
        """

        if not careful:
            return await self._refresh_distance(call, owner)
        await asyncio.sleep(_COLLISION_SETTLE_SEC)
        first = await self._refresh_distance(call, owner)
        second = await self._refresh_distance(call, owner)
        readings = [value for value in (first, second) if value is not None and value > 0]
        if readings:
            return min(readings)
        if first == 0 or second == 0:
            return 0
        return None

    async def _motion_step(
        self,
        call: ToolCall,
        owner: str,
        *,
        action: str,
        speed: int,
        stop_distance_mm: int | None = None,
        duration_ms: int | None = None,
        until_yaw_delta_deg: float | None = None,
    ) -> ToolResult:
        arguments: dict[str, Any] = {"action": action, "speed": speed}
        if stop_distance_mm is not None:
            arguments["_stop_distance_mm"] = int(stop_distance_mm)
        if duration_ms is not None:
            arguments["_duration_ms"] = int(duration_ms)
        if until_yaw_delta_deg is not None:
            arguments["_until_yaw_delta_deg"] = float(until_yaw_delta_deg)
        started = time.monotonic()
        result = await self._perform(
            call,
            owner,
            name="wonderbot_motion",
            arguments=arguments,
        )
        self._motion_time_ms += (time.monotonic() - started) * 1000
        return result

    async def _await_settled_frame(self) -> None:
        # 手机预览有传输延迟，刚动完拿到的帧可能还是上一个姿态或运动模糊。
        remaining = self._view_changed_at + _FRAME_SETTLE_SEC - time.monotonic()
        if remaining > 0:
            await asyncio.sleep(min(remaining, _FRAME_SETTLE_SEC))

    async def _sample_frame(self) -> bytes | None:
        if self._frame_provider is None:
            return None
        await self._await_settled_frame()
        return self._frame_provider()

    async def _perform(
        self,
        parent: ToolCall,
        owner: str,
        *,
        name: str,
        arguments: dict[str, Any],
    ) -> ToolResult:
        result = await self._control.perform(
            ToolCall(
                call_id=f"{parent.call_id}:{uuid4().hex[:8]}",
                session_id=parent.session_id,
                name=name,
                arguments=arguments,
                timestamp_ms=_now_ms(),
            ),
            owner=owner,
        )
        if _changes_view(name, arguments):
            self._view_changed_at = time.monotonic()
        return result

    async def _stop_motion(self, *, owner: str = "") -> None:
        call = ToolCall(
            call_id=f"skill_stop_{uuid4().hex[:8]}",
            session_id="default",
            name="wonderbot_motion",
            arguments={"action": "stop"},
            timestamp_ms=_now_ms(),
        )
        try:
            await self._control.perform(call, owner=owner)
        except asyncio.CancelledError:
            # 停车是收尾动作，取消也不能让它掀掉后面的结果上报。
            pass
        except Exception:
            pass

    def _remember_hit(self, reason: str) -> None:
        self._state.note_hit(reason)

    def _fresh_yaw(self) -> float | None:
        pose = self._state.pose_snapshot()
        if pose.yaw_deg is None:
            return None
        if pose.source in {"none", "uwb"}:
            return None
        return float(pose.yaw_deg)

    def _has_active_mission(self) -> bool:
        if self._mission_provider is None:
            return False
        try:
            state = self._mission_provider()
            missions = state if isinstance(state, (list, tuple)) else getattr(state, "missions", ())
            return any(
                str(mission.get("status", "") if isinstance(mission, dict) else getattr(mission, "status", ""))
                in {"active", "running"} for mission in missions
            )
        except Exception:
            return False

    async def _publish(self, result: ToolResult) -> None:
        if self._result_sink is not None:
            await self._result_sink(result)

    def _consume_active_task(self, task: asyncio.Task[None]) -> None:
        self._active_task = None
        self._active_call_id = ""
        self._consume_task(task)

    @staticmethod
    def _consume_task(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        try:
            task.exception()
        except (asyncio.CancelledError, Exception):
            pass


def _model_facing_details(details: dict[str, Any]) -> dict[str, Any]:
    compact = dict(details)
    compact.pop("scan_trail", None)
    if isinstance(compact.get("evidence"), dict):
        compact["evidence"] = _compact_evidence(compact["evidence"])
    if isinstance(compact.get("best_probe"), dict):
        compact["best_probe"] = _compact_evidence(compact["best_probe"])
    return compact


def _compact_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "source",
        "visible",
        "clear",
        "blocked",
        "contact",
        "offset",
        "height_ratio",
        "edge",
        "confidence",
        "step",
        "hit_tier",
    )
    return {key: payload[key] for key in keys if key in payload}


def _store_vl_jpeg(jpeg: bytes | None) -> str:
    if not jpeg:
        return ""
    try:
        from utils.telemetry import get_monitor

        return str(get_monitor().store_media_bytes(bytes(jpeg)) or "")
    except Exception:
        return ""


def _look_every_from_evidence(evidence: dict[str, Any]) -> int:
    """Look less often once the box is large: a near target tolerates more steps."""

    height = _bounded_float((evidence or {}).get("height_ratio"), 0.0, 0.0, 1.0)
    if height >= 0.28 or _strict_bool((evidence or {}).get("clear")):
        return 4
    if height >= 0.16:
        return 3
    if abs(_align_error_from_evidence(evidence or {})) > 0.13:
        return 1
    return _LOOK_EVERY_FORWARD_STEPS


def _jpeg_downscale(jpeg: bytes, max_edge: int) -> bytes:
    try:
        from PIL import Image
    except Exception:
        return jpeg
    try:
        image = Image.open(io.BytesIO(jpeg))
        image = image.convert("RGB")
        width, height = image.size
        longest = max(width, height)
        if longest > max_edge:
            scale = max_edge / float(longest)
            image = image.resize(
                (max(1, int(width * scale)), max(1, int(height * scale))),
                Image.Resampling.BILINEAR,
            )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=70)
        return buffer.getvalue()
    except Exception:
        return jpeg


def _padded_crop_window(
    box: tuple[float, float, float, float],
    pad: float = _LOCATE_REFINE_PAD,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    width = max(0.01, x2 - x1)
    height = max(0.01, y2 - y1)
    pad_x = max(0.04, width * pad)
    pad_y = max(0.04, height * pad)
    return (
        max(0.0, x1 - pad_x),
        max(0.0, y1 - pad_y),
        min(1.0, x2 + pad_x),
        min(1.0, y2 + pad_y),
    )


def _map_local_box_to_frame(
    local: tuple[float, float, float, float],
    window: tuple[float, float, float, float],
) -> list[float]:
    wx1, wy1, wx2, wy2 = window
    span_x = wx2 - wx1
    span_y = wy2 - wy1
    return [
        wx1 + local[0] * span_x,
        wy1 + local[1] * span_y,
        wx1 + local[2] * span_x,
        wy1 + local[3] * span_y,
    ]


def _jpeg_crop_window(
    jpeg: bytes,
    window: tuple[float, float, float, float],
) -> bytes | None:
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        width, height = image.size
        if width <= 1 or height <= 0:
            return None
        x1, y1, x2, y2 = window
        left = max(0, min(width - 1, int(x1 * width)))
        top = max(0, min(height - 1, int(y1 * height)))
        right = max(left + 1, min(width, int(x2 * width)))
        bottom = max(top + 1, min(height, int(y2 * height)))
        if right - left < 8 or bottom - top < 8:
            return None
        cropped = image.crop((left, top, right, bottom))
        buffer = io.BytesIO()
        cropped.save(buffer, format="JPEG", quality=80)
        return buffer.getvalue()
    except Exception:
        return None


def _jpeg_size(jpeg: bytes) -> tuple[int, int] | None:
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        with Image.open(io.BytesIO(jpeg)) as image:
            return int(image.size[0]), int(image.size[1])
    except Exception:
        return None


def _frame_signature(jpeg: bytes) -> bytes | None:
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        image = Image.open(io.BytesIO(jpeg)).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
        return image.tobytes()
    except Exception:
        return None


def _frames_are_static(frames: list[bytes]) -> bool:
    if len(frames) < 2:
        return False
    signatures = [_frame_signature(frame) for frame in frames]
    if any(item is None or len(item) == 0 for item in signatures):
        return False
    first = signatures[0]
    if first is None:
        return False
    total = 0.0
    count = 0
    for other in signatures[1:]:
        if other is None or len(other) != len(first):
            return False
        total += sum(abs(a - b) for a, b in zip(first, other, strict=False))
        count += len(first)
    if count <= 0:
        return False
    return (total / count) / 255.0 <= _FRAME_STATIC_MAX_DELTA


def _bbox_height_ratio(bbox: Any, image_size: Any) -> float:
    if not isinstance(bbox, list) or len(bbox) < 4:
        return 0.0
    if not isinstance(image_size, list) or len(image_size) < 2:
        return 0.0
    try:
        height = float(image_size[1])
        face_height = max(0.0, float(bbox[3]) - float(bbox[1]))
    except (TypeError, ValueError):
        return 0.0
    if height <= 0:
        return 0.0
    return max(0.0, min(1.0, face_height / height))


def _now_ms() -> int:
    return int(time.time() * 1000)


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _bounded_float(value: Any, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _parse_offset(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return max(-1.0, min(1.0, float(value)))
    text = str(value or "").strip().casefold()
    if text in {"left", "l"}:
        return -0.4
    if text in {"right", "r"}:
        return 0.4
    return 0.0


def _evidence_offset(evidence: dict[str, Any]) -> float:
    return _parse_offset((evidence or {}).get("offset"))


def _evidence_pitch(evidence: dict[str, Any]) -> float:
    return _parse_offset((evidence or {}).get("pitch_offset"))


def _align_error(offset: float) -> float:
    """Horizontal error relative to the left-of-center chassis aim point.

    ``offset`` is a fraction of the image width: 0 means the target centre sits
    on the vertical centre line, +0.5 means it sits on the right edge.
    """

    return float(offset) - _ALIGN_AIM_X


def _align_error_from_evidence(evidence: dict[str, Any]) -> float:
    """Horizontal error, pushed outwards when the box is cut by an image edge."""

    error = _align_error(_evidence_offset(evidence))
    edge = str((evidence or {}).get("edge") or "")
    if edge == "left":
        return error - _ALIGN_EDGE_BIAS
    if edge == "right":
        return error + _ALIGN_EDGE_BIAS
    return error


def _parse_bbox(value: Any, image_size: tuple[int, int] | None) -> tuple[float, float, float, float] | None:
    """Convert a model box into 0-1 fractions of the frame.

    Qwen3-VL grounding uses 0-1000 relative coords: pixel = value / 1000 * size.
    Values already in 0-1 are accepted as a fallback. Only values above 1000 are
    treated as raw pixels of ``image_size``.
    """

    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        numbers = [float(item) for item in value[:4]]
    except (TypeError, ValueError):
        return None
    if any(item != item for item in numbers):  # NaN
        return None
    peak = max(abs(item) for item in numbers)
    if peak <= 1.5:
        pass
    elif peak <= _QWEN_BBOX_SCALE + 0.5:
        numbers = [item / _QWEN_BBOX_SCALE for item in numbers]
    else:
        if image_size is None:
            return None
        width, height = float(image_size[0]), float(image_size[1])
        if width <= 0 or height <= 0:
            return None
        numbers = [
            numbers[0] / width,
            numbers[1] / height,
            numbers[2] / width,
            numbers[3] / height,
        ]
    x1, x2 = sorted((numbers[0], numbers[2]))
    y1, y2 = sorted((numbers[1], numbers[3]))
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
    if (x2 - x1) <= 0.01 or (y2 - y1) <= 0.01:
        return None
    return x1, y1, x2, y2


def _strafe_ms_for_mm(distance_mm: int, speed: int) -> int:
    """Turn a lateral millimetre budget into a motion pulse at the current speed."""

    mm_per_sec = _STRAFE_MM_PER_SEC_AT_100 * max(30, int(speed)) / 100.0
    return max(160, min(1500, round(int(distance_mm) / mm_per_sec * 1000)))


def _bbox_blocks_forward_path(box: tuple[float, float, float, float] | None) -> bool:
    """True when a box overlaps the center drive corridor and is large enough."""

    if box is None:
        return False
    x1, y1, x2, y2 = box
    overlap = min(x2, _PATH_CORRIDOR_X2) - max(x1, _PATH_CORRIDOR_X1)
    if overlap <= 0.04:
        return False
    height_ratio = y2 - y1
    area_ratio = (x2 - x1) * height_ratio
    return height_ratio >= _PATH_MIN_HEIGHT_RATIO or area_ratio >= _PATH_MIN_AREA_RATIO


def _bbox_metrics(box: tuple[float, float, float, float] | None) -> dict[str, Any]:
    """Derive the numbers the controller needs from a normalized box."""

    if box is None:
        return {
            "bbox": None,
            "offset": 0.0,
            "pitch_offset": 0.0,
            "width_ratio": 0.0,
            "height_ratio": 0.0,
            "area_ratio": 0.0,
            "edge": "",
        }
    x1, y1, x2, y2 = box
    touches_left = x1 <= _ALIGN_EDGE_MARGIN
    touches_right = x2 >= 1.0 - _ALIGN_EDGE_MARGIN
    if touches_left and touches_right:
        edge = "both"
    elif touches_left:
        edge = "left"
    elif touches_right:
        edge = "right"
    else:
        edge = ""
    width_ratio = x2 - x1
    height_ratio = y2 - y1
    return {
        "bbox": [round(value, 3) for value in box],
        "bbox_1000": [int(round(value * _QWEN_BBOX_SCALE)) for value in box],
        "offset": round((x1 + x2) / 2.0 - 0.5, 4),
        "pitch_offset": round((y1 + y2) / 2.0 - 0.5, 4),
        "width_ratio": round(width_ratio, 4),
        "height_ratio": round(height_ratio, 4),
        "area_ratio": round(width_ratio * height_ratio, 4),
        "edge": edge,
    }


def _normalize_pixel_bbox(bbox: Any, image_size: Any) -> tuple[float, float, float, float] | None:
    """Convert a pixel-space detector box plus its frame size to fractions."""

    if not isinstance(image_size, (list, tuple)) or len(image_size) < 2:
        return None
    try:
        size = (int(float(image_size[0])), int(float(image_size[1])))
    except (TypeError, ValueError):
        return None
    if size[0] <= 0 or size[1] <= 0:
        return None
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    try:
        pixels = [float(item) for item in bbox[:4]]
    except (TypeError, ValueError):
        return None
    return _parse_bbox(
        [
            pixels[0] / size[0],
            pixels[1] / size[1],
            pixels[2] / size[0],
            pixels[3] / size[1],
        ],
        size,
    )


def _rotate_plan(*, frames_after_hit: int, hit_error: float, forward: str) -> float:
    """Signed degrees to centre the hit frame; positive keeps the scan direction.

    Rotating the chassis one way slides the scene the other way, so the angle
    that recentres the target is the offset inside the hit frame minus however
    far the sweep travelled past it. Going around the other side is preferred
    whenever that arc is shorter, instead of always reversing the sweep.
    """

    # 以扫描方向为正。forward=rotate_left 时继续转会让画面里的目标向右移。
    scene_sign = 1.0 if forward == "rotate_left" else -1.0
    direct = (-hit_error * _CAMERA_HFOV_DEG * scene_sign) - frames_after_hit * _ROTATE_STEP_DEG
    if abs(direct) <= _FULL_CIRCLE_DEG / 2.0:
        return direct
    wrapped = direct - _FULL_CIRCLE_DEG if direct > 0 else direct + _FULL_CIRCLE_DEG
    return wrapped if abs(wrapped) < abs(direct) else direct


def _rotate_duration_ms(degrees: float) -> int:
    scaled = round(abs(float(degrees)) * _ROTATE_MS_PER_DEG)
    return max(_ALIGN_MIN_DURATION_MS, min(_SCAN_ROTATE_DURATION_MS, scaled))


def _yaw_hold_ms(degrees: float) -> int:
    return max(1200, min(5000, round(abs(float(degrees)) * 45.0 + 800.0)))


def _drive_ms_for_m(distance_m: float, speed: int) -> int:
    mm_per_sec = _DRIVE_MM_PER_SEC_AT_100 * max(30, int(speed)) / 100.0
    return max(160, min(1500, round(abs(float(distance_m)) * 1000.0 / mm_per_sec * 1000.0)))


def _changes_view(name: str, arguments: dict[str, Any]) -> bool:
    """Servo pitch changes the camera view just as much as chassis motion does."""

    if name == "wonderbot_servo":
        return True
    if name != "wonderbot_motion":
        return False
    return str(arguments.get("action") or "") != "stop"


def _collision_step(
    distance: int | None,
    threshold_mm: int,
    speed: int,
    *,
    micro_mode: bool,
    step_index: int = 0,
) -> tuple[int, int]:
    micro_speed = min(int(speed), _COLLISION_MICRO_SPEED)
    near_mm = int(threshold_mm) + 50
    if micro_mode or distance is None or distance <= near_mm:
        duration_ms, step_speed = _COLLISION_STEP_MICRO_MS, micro_speed
    elif distance <= _COLLISION_MID_MM:
        duration_ms, step_speed = _COLLISION_STEP_NEAR_MS, micro_speed
    elif distance <= _COLLISION_FAR_MM:
        duration_ms, step_speed = _COLLISION_STEP_MID_MS, min(int(speed), 40)
    else:
        duration_ms, step_speed = _COLLISION_STEP_FAR_MS, min(int(speed), 45)
    shrink = _COLLISION_STEP_SHRINK ** max(0, int(step_index))
    duration_ms = max(_COLLISION_MIN_STEP_MS, round(duration_ms * shrink))
    step_speed = max(30, round(step_speed * shrink))
    return duration_ms, step_speed


def _collision_no_progress(previous: int, distance: int | None) -> bool:
    if distance is None or distance <= 0:
        return False
    return distance >= previous - _STALL_EPS_MM


def _align_duration_ms(error: float) -> int:
    """Turn a horizontal error into a rotation pulse via the camera geometry.

    The error is a fraction of the image width, so it maps to an angle through
    the horizontal field of view, and the angle maps to a pulse through the
    measured rotation rate. Damping keeps a noisy box from causing oscillation.
    """

    degrees = abs(float(error)) * _CAMERA_HFOV_DEG * _ALIGN_DAMPING
    scaled = round(degrees * _ROTATE_MS_PER_DEG)
    return max(_ALIGN_MIN_DURATION_MS, min(_ALIGN_MAX_DURATION_MS, scaled))


def _parse_confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _face_is_clear(bbox: Any, image_size: Any) -> bool:
    if not isinstance(image_size, list) or len(image_size) < 2:
        return False
    try:
        width, height = float(image_size[0]), float(image_size[1])
    except (TypeError, ValueError):
        return False
    if width <= 0 or height <= 0:
        return False
    area = _bbox_area(bbox)
    if area <= 0 or not isinstance(bbox, list) or len(bbox) < 4:
        return False
    try:
        face_height = max(0.0, float(bbox[3]) - float(bbox[1]))
    except (TypeError, ValueError):
        return False
    return (area / (width * height)) >= 0.08 or (face_height / height) >= 0.35


def _bbox_area(value: Any) -> float:
    if not isinstance(value, list) or len(value) < 4:
        return 0.0
    try:
        return max(0.0, float(value[2]) - float(value[0])) * max(
            0.0,
            float(value[3]) - float(value[1]),
        )
    except (TypeError, ValueError):
        return 0.0


def _json_object(text: str) -> dict[str, Any]:
    value = str(text or "").strip()
    if value.startswith("```"):
        value = value.strip("`")
        if value.startswith("json"):
            value = value[4:].strip()
    start, end = value.find("{"), value.rfind("}")
    if start >= 0 and end > start:
        value = value[start:end + 1]
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _strict_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().casefold() in {"true", "1", "yes"}
