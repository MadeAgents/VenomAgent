# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from devices.common.contracts import ToolSpec


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    **properties,
                    "reply": {
                        "type": "string",
                        "description": "需要向用户说话时填简短一句，否则传空字符串。",
                    },
                },
                "required": [*required, "reply"],
                "additionalProperties": False,
            },
        },
    }


_LOOK = {
    "look": {
        "type": "string",
        "enum": ["keep", "up", "down"],
        "description": "搜索前支架俯仰调整，默认 keep 不动。",
    }
}
_TARGET_ALIGN = {
    "target": {
        "type": "string",
        "description": "要对准的物体或人物；偏左/右时技能会先转到画面中心偏左约0.08画面宽。",
    }
}

WONDERBOT_MOTION_TOOL = _tool(
    "wonderbot_motion",
    "底盘单步动作，走完自动停车。方向以手机画面为准：画面左=车的左边；"
    "rotate_left/right 原地转向画面左/右侧，left/right 向画面左/右平移，forward 为画面正前方。"
    "默认保持不动，仅在用户要求或任务需要时调用；每步后看新画面再决定，不要无依据来回修正。"
    "蓝牙断开且重连失败时，如实告知用户检查小车电源和蓝牙。",
    {
        "action": {
            "type": "string",
            "enum": [
                "stop", "forward", "backward", "left", "right",
                "left_forward", "right_forward", "left_back", "right_back",
                "rotate_left", "rotate_right",
            ],
        },
        "speed": {
            "type": "integer",
            "minimum": 30,
            "maximum": 100,
            "description": "可选速度，省略沿用当前值。",
        },
    },
    ["action"],
)
WONDERBOT_SERVO_TOOL = _tool(
    "wonderbot_servo",
    "手机支架俯仰，仅上下（每次15°），不能左右看；要看左右用 wonderbot_motion 的 rotate。"
    "越界会被拒绝并返回当前可用方向。",
    {
        "direction": {
            "type": "string",
            "enum": ["up", "down"],
            "description": "up=抬头15°，down=低头15°。",
        },
    },
    ["direction"],
)
WONDERBOT_CONFIGURE_TOOL = _tool(
    "wonderbot_configure",
    "修改默认速度或 RGB 灯，不用于移动。避障只接受 false，固件避障禁止开启。"
    "停车用 wonderbot_motion 的 stop。",
    {
        "speed": {"type": "integer", "minimum": 30, "maximum": 100},
        "rgb": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 255},
            "minItems": 3,
            "maxItems": 3,
        },
        "avoidance_enabled": {"type": "boolean", "enum": [False]},
    },
    [],
)
WONDERBOT_GET_STATUS_TOOL = _tool(
    "wonderbot_get_status",
    "读取连接、速度、俯仰、超声波距离和电池电压。仅在用户询问或排查异常时用，不要频繁轮询。",
    {},
    [],
)
WONDERBOT_FACE_CENTER_TOOL = _tool(
    "wonderbot_face_center",
    "闲时跟脸模式：把人脸保持在画面中心偏左约0.08（旋转+俯仰）。多张脸时跟当前说话人，"
    "有任务或技能运行时自动让路。用户说看着我、叫小欧且无任务时开启；说停跟脸时关闭。"
    "不用于找物体或改变前进方向。",
    {
        "enabled": {"type": "boolean", "description": "true 开启，false 关闭。"},
        "target": {"type": "string", "description": "auto、person_id 或 track_id，默认 auto。"},
    },
    ["enabled"],
)
WONDERBOT_STRAIGHT_UNTIL_DESTINATION_TOOL = _tool(
    "wonderbot_straight_until_destination",
    "直行到急停距离（约200mm）停下，不碰撞；用于走到某物跟前。"
    "目的地偏左/右时可传 target 先转到画面中心偏左约0.08。目标看不见会失败，不要用它搜索。"
    "不要用于碰撞。",
    {**_TARGET_ALIGN},
    [],
)
WONDERBOT_STRAIGHT_UNTIL_COLLISION_TOOL = _tool(
    "wonderbot_straight_until_collision",
    "用户明确要求碰到、顶到、撞一下某物时用。"
    "碰撞采用分级逼近：先大步后小步，越近步子越小；每步之间停下静置测距，"
    "确认顶住就立刻收工，不会反复顶同一个东西。"
    "目标偏左/右可传 target 先转到画面中心偏左约0.08；找东西先调整视角再 look_target。"
    "这是唯一允许越过200mm急停线的技能，仅限明确的碰撞意图。",
    {
        **_TARGET_ALIGN,
        "contact_distance_mm": {
            "type": "integer",
            "minimum": 20,
            "maximum": 150,
            "description": "接触阈值，默认 40mm。",
        },
    },
    [],
)
WONDERBOT_STRAIGHT_UNTIL_TARGET_TOOL = _tool(
    "wonderbot_straight_until_target",
    "目标已在画面但太远、看不清时用：先转到画面中心偏左约0.08，低速走近，边走边确认，看清即停。"
    "目标当前不可见时先调整视角再 look_target；已经看清时不要再调用。"
    "可传 look 先调俯仰。",
    {**_LOOK, **_TARGET_ALIGN},
    ["target"],
)
WONDERBOT_OBSTACLE_GET_AROUND_TOOL = _tool(
    "wonderbot_obstacle_get_around",
    "正前方前进路径被挡时向左或右平移绕开，车头不转；障碍偏画面右就向左平移，反之亦然。"
    "若刚才撞过并记下了坐标，会先按 UWB/IMU 位姿规划后退、转向、前进离开接触面，再平移。"
    "超声波约 250mm 内、或画面中心直行带上有足够大的物体，都会当作挡路并开始平移。"
    "会小步平移，正前方超声波大于 200mm 后再向侧面走约 150mm 就停；建议传 target，绕开后自动重新对准该目标。"
    "超声波远且画面路径上也没有挡路物体时会被拒绝。",
    {
        **_TARGET_ALIGN,
        "direction": {
            "type": "string",
            "enum": ["left", "right"],
            "description": "平移方向，必须明确指定。",
        },
    },
    ["direction"],
)
WONDERBOT_FOLLOW_PERSON_TOOL = _tool(
    "wonderbot_follow_person",
    "跟着画面中可见的人走：对准到画面中心偏左约0.08后低速前进，人到急停距离即停；目标丢失会停下。"
    "看不见目标时先调整视角再 look_target。",
    {
        "target": {
            "type": "string",
            "description": "要跟随的人物名称、display_name、person_id 或 track_id。",
        },
    },
    ["target"],
)

WONDERBOT_MOTION_SPEC = ToolSpec(
    name="wonderbot_motion",
    model_schema=WONDERBOT_MOTION_TOOL,
    timeout_ms=30_000,
    concurrency_key="wonderbot_ble",
    post_action_frame_sync=True,
    resource_id="wonderbot.chassis",
    affects_resource_id="browser.phone_camera",
    moves_body=True,
)
WONDERBOT_SERVO_SPEC = ToolSpec(
    name="wonderbot_servo",
    model_schema=WONDERBOT_SERVO_TOOL,
    timeout_ms=30_000,
    concurrency_key="wonderbot_ble",
    post_action_frame_sync=True,
    resource_id="wonderbot.phone_mount",
    affects_resource_id="browser.phone_camera",
)
WONDERBOT_CONFIGURE_SPEC = ToolSpec(
    name="wonderbot_configure",
    model_schema=WONDERBOT_CONFIGURE_TOOL,
    timeout_ms=30_000,
    concurrency_key="wonderbot_ble",
)
WONDERBOT_GET_STATUS_SPEC = ToolSpec(
    name="wonderbot_get_status",
    model_schema=WONDERBOT_GET_STATUS_TOOL,
    timeout_ms=30_000,
    concurrency_key="wonderbot_ble",
)
WONDERBOT_FACE_CENTER_SPEC = ToolSpec(
    name="wonderbot_face_center",
    model_schema=WONDERBOT_FACE_CENTER_TOOL,
    timeout_ms=10_000,
    concurrency_key="wonderbot_ble",
    resource_id="wonderbot.phone_mount",
    affects_resource_id="browser.phone_camera",
)


def _skill_spec(name: str, schema: dict[str, Any]) -> ToolSpec:
    return ToolSpec(
        name=name,
        model_schema=schema,
        timeout_ms=130_000,
        concurrency_key="wonderbot_ble",
        post_action_frame_sync=True,
        resource_id="wonderbot.chassis",
        affects_resource_id="browser.phone_camera",
        moves_body=True,
    )


WONDERBOT_STRAIGHT_UNTIL_DESTINATION_SPEC = _skill_spec(
    "wonderbot_straight_until_destination",
    WONDERBOT_STRAIGHT_UNTIL_DESTINATION_TOOL,
)
WONDERBOT_STRAIGHT_UNTIL_COLLISION_SPEC = _skill_spec(
    "wonderbot_straight_until_collision",
    WONDERBOT_STRAIGHT_UNTIL_COLLISION_TOOL,
)
WONDERBOT_STRAIGHT_UNTIL_TARGET_SPEC = _skill_spec(
    "wonderbot_straight_until_target",
    WONDERBOT_STRAIGHT_UNTIL_TARGET_TOOL,
)
WONDERBOT_OBSTACLE_GET_AROUND_SPEC = _skill_spec(
    "wonderbot_obstacle_get_around",
    WONDERBOT_OBSTACLE_GET_AROUND_TOOL,
)
WONDERBOT_FOLLOW_PERSON_SPEC = _skill_spec(
    "wonderbot_follow_person",
    WONDERBOT_FOLLOW_PERSON_TOOL,
)
