# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import time

from devices.common.contracts import DeviceDescription, ToolBinding

from .config import WonderBotConfig, load_wonderbot_config
from .control import WonderBotControlHandler, model_facing_ble_error
from .protocol import command_avoidance, command_servo, command_speed
from .state import WonderBotState
from .skills import WonderBotSkillRuntime
from .tools import (
    WONDERBOT_CONFIGURE_SPEC,
    WONDERBOT_FACE_CENTER_SPEC,
    WONDERBOT_FOLLOW_PERSON_SPEC,
    WONDERBOT_GET_STATUS_SPEC,
    WONDERBOT_MOTION_SPEC,
    WONDERBOT_OBSTACLE_GET_AROUND_SPEC,
    WONDERBOT_SERVO_SPEC,
    WONDERBOT_STRAIGHT_UNTIL_COLLISION_SPEC,
    WONDERBOT_STRAIGHT_UNTIL_DESTINATION_SPEC,
    WONDERBOT_STRAIGHT_UNTIL_TARGET_SPEC,
)
from .transport import WonderBotBleTransport
from .uwb import UwbFix, UwbSerialReader
from .uwb.geometry import render_uwb_text
from .uwb.pose import ImuSample

_IMU_POSE_LOG_SEC = 0.5

_CONTROL_CAPABILITIES = {'control.motion': 'wonderbot_motion',
 'control.servo': 'wonderbot_servo',
 'control.configuration': 'wonderbot_configure',
 'control.status': 'wonderbot_get_status',
 'control.face_center': 'wonderbot_face_center',
 'control.straight_until_collision': 'wonderbot_straight_until_collision',
 'control.straight_until_destination': 'wonderbot_straight_until_destination',
 'control.straight_until_target': 'wonderbot_straight_until_target',
 'control.obstacle_get_around': 'wonderbot_obstacle_get_around',
 'control.follow_person': 'wonderbot_follow_person'}

WONDERBOT_DEVICE_PROMPT = (
    "你是 WonderBot 小车：手机摄像头是眼睛，麦克风是耳，扬声器是嘴，默认保持不动。"
    "方向以手机画面为准：画面左=车的左边。"
    "以下只说明每个工具的用途，本轮该调用哪一个由「决策顺序」决定："
    "找东西先规划可能位置，用已有移动工具过去并调整视角，再调用 look_target；"
    "wonderbot_straight_until_target 走近已经看见但太远、太小、看不清的目标；"
    "wonderbot_straight_until_collision 一直走到碰上、顶住目标；"
    "wonderbot_straight_until_destination 走到目标前方停下，不接触目标；"
    "wonderbot_obstacle_get_around 正前方前进路径被挡时向空的一侧平移绕开，车头不转；"
    "刚撞过并记下坐标时，绕障会先按位姿规划后退/转向/前进，再平移；"
    "最新画面里直行方向上有纸箱等挡路物体就调用它，不要先直行；"
    "wonderbot_follow_person 跟着人一起走；"
    "wonderbot_servo 只调上下俯仰（每次 15°），左右视野只能靠 rotate 原地转；"
    "wonderbot_motion 的 stop 停止或取消正在运行的任何技能；"
    "wonderbot_face_center 空闲时跟脸，有任务时会自动让路。"
    "这些技能都是闭环的：发起后它自己执行完并返回结果，等待结果期间不要重复发起同一个技能，也不要另发底盘动作。"
    "每次拿到新画面或新的技能结果再判断下一步，不要在没有新证据时反复修正方向。"
    "蓝牙断连且重连失败时如实告知用户检查小车电源和蓝牙，不要假装动作已完成。"
)


class WonderBotAdapter:
    """Device-side connection, capabilities and local tool execution."""

    tool_specs = (
        WONDERBOT_MOTION_SPEC,
        WONDERBOT_SERVO_SPEC,
        WONDERBOT_CONFIGURE_SPEC,
        WONDERBOT_GET_STATUS_SPEC,
        WONDERBOT_FACE_CENTER_SPEC,
        WONDERBOT_STRAIGHT_UNTIL_COLLISION_SPEC,
        WONDERBOT_STRAIGHT_UNTIL_DESTINATION_SPEC,
        WONDERBOT_STRAIGHT_UNTIL_TARGET_SPEC,
        WONDERBOT_OBSTACLE_GET_AROUND_SPEC,
        WONDERBOT_FOLLOW_PERSON_SPEC,
    )
    device_prompt = WONDERBOT_DEVICE_PROMPT

    def __init__(
        self,
        *,
        config: WonderBotConfig | None = None,
        session_id: str | None = None,
        observer=None,
    ) -> None:
        config = config or load_wonderbot_config()
        self.config = config
        self.state = WonderBotState(
            speed=config.default_speed,
            servo_angle=config.default_servo_angle,
            status_max_age_sec=config.status_max_age_sec,
            soft_stop_distance_mm=config.soft_stop_distance_mm,
            uwb_stale_ms=config.uwb.stale_ms,
            imu_stale_ms=500,
        )
        self.transport = WonderBotBleTransport(
            address=config.address,
            device_name=config.device_name,
            scan_timeout_sec=config.scan_timeout_sec,
            service_uuid=config.service_uuid,
            write_uuid=config.write_uuid,
            notify_uuid=config.notify_uuid,
            status_callback=self.state.update_uplink,
            reconnect_timeout_sec=config.reconnect_timeout_sec,
            reconnect_interval_sec=config.reconnect_interval_sec,
        )
        self.transport.set_on_connected(self._restore_body)
        self.control = WonderBotControlHandler(
            transport=self.transport,
            state=self.state,
        )
        self.skills = WonderBotSkillRuntime(
            control=self.control,
            state=self.state,
            observer=observer,
        )
        self.control.set_exclusive_canceller(self.skills.cancel_active)
        self._uwb = UwbSerialReader(config.uwb, on_fix=self.accept_uwb)
        self._ready = False
        self._reconnect_task: asyncio.Task | None = None
        self._last_pose_log_mono = 0.0
        self.control.set_pose_memory_sink(None)

    async def _restore_body(self) -> None:
        await self.transport.send(command_avoidance(False))
        await self.transport.send(command_speed(self.state.speed))
        await self.transport.send(command_servo(self.state.servo_angle))
        self.state.avoidance_enabled = False
        self.state.note_connected()
        self._ready = True

    async def connect(self) -> None:
        self._uwb.start()
        try:
            await self.transport.connect()
        except Exception as exc:
            self.state.note_disconnect(
                model_facing_ble_error(exc, self.config.reconnect_timeout_sec)
            )
            raise
        self.state.connected = self.transport.connected
        if self.transport.connected:
            self.state.note_connected()

    def start_background_reconnect(self, *, interval_sec: float | None = None) -> None:
        """Keep retrying BLE in the background after a failed startup connect.

        Each round reuses the transport's own bounded reconnect window, so the
        loop stays cheap while the car is off; success restores body state via
        the transport's on_connected hook.
        """

        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        if interval_sec is not None:
            interval = max(0.01, float(interval_sec))
        else:
            interval = max(2.0, float(self.config.reconnect_interval_sec))
        self._reconnect_task = asyncio.create_task(
            self._reconnect_loop(interval_sec=interval),
            name="wonderbot-ble-reconnect",
        )

    async def _reconnect_loop(self, *, interval_sec: float) -> None:
        while not self.transport.connected:
            try:
                await self.connect()
                print("[wonderbot] 蓝牙已在后台重连成功", flush=True)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(
                    f"[wonderbot] 蓝牙重连仍失败，{interval_sec:g}s 后重试: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            await asyncio.sleep(interval_sec)

    async def shutdown(self) -> None:
        task, self._reconnect_task = self._reconnect_task, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self.skills.shutdown()
        await self.control.shutdown()
        await self._uwb.shutdown()
        self._ready = False

    def bind_skill_runtime(
        self,
        *,
        mission_provider=None,
        frame_provider=None,
        llm_client=None,
        progress=None,
    ) -> None:
        del progress
        self.skills.bind_runtime(
            mission_provider=mission_provider,
            frame_provider=frame_provider,
            llm_client=llm_client,
        )

    def accept_uwb(self, sample: UwbFix) -> None:
        self.state.note_uwb(sample)
        self._log_pose_feedback(force=True)

    def accept_imu(self, sample: ImuSample) -> None:
        self.state.note_imu(sample)
        self._log_pose_feedback(force=False)

    def _log_pose_feedback(self, *, force: bool) -> None:
        now = time.monotonic()
        if not force and now - self._last_pose_log_mono < _IMU_POSE_LOG_SEC:
            return
        self._last_pose_log_mono = now
        print(f"[wonderbot] {format_pose_feedback(self.state)}", flush=True)

    def pose_snapshot(self, now_ms: int | None = None) -> dict[str, object]:
        return self.state.pose_snapshot(now_ms).as_brain_dict()

    def accept_face_annotation(self, annotation) -> None:
        self.skills.accept_face_annotation(annotation)

    def accept_asr_signal(self, signal) -> None:
        self.skills.accept_asr_signal(signal)

    def describe_state(self) -> str:
        return self.state.describe()

    def describe(self) -> DeviceDescription:
        skill_tools = {spec.name for spec in (
            WONDERBOT_FACE_CENTER_SPEC, WONDERBOT_STRAIGHT_UNTIL_COLLISION_SPEC,
            WONDERBOT_STRAIGHT_UNTIL_DESTINATION_SPEC, WONDERBOT_STRAIGHT_UNTIL_TARGET_SPEC,
            WONDERBOT_OBSTACLE_GET_AROUND_SPEC, WONDERBOT_FOLLOW_PERSON_SPEC,
        )}
        return DeviceDescription(
            control=dict(_CONTROL_CAPABILITIES),
            tool_bindings=tuple(ToolBinding(spec=spec, handler=(
                self.skills if spec.name in skill_tools else self.control)) for spec in self.tool_specs),
            device_prompt=self.device_prompt,
        )

    def accept_sensor(self, message):
        from .uwb.pose import imu_from_message
        sample = imu_from_message(message)
        if sample is not None:
            self.accept_imu(sample)


def format_pose_feedback(state: WonderBotState) -> str:
    uwb = state.uwb
    if uwb is not None and uwb.available:
        uwb_text = (
            f"UWB q={uwb.quality:3d} r={uwb.distance_m:.3f}m "
            f"ang={uwb.raw_angle_deg:+.2f}° "
            f"车体系 x={uwb.x_m:+.3f} y={uwb.y_m:+.3f}"
        )
    else:
        uwb_text = render_uwb_text(None, stale=True)
    pose = state.pose_snapshot()
    return f"{uwb_text} | {pose.as_text()}"
