# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Purposeful built-in event declarations and existing content descriptions."""
from __future__ import annotations

EXTERNAL_EVENTS = {
    "user.input": "收到用户文本或最终语音内容；供判断如何处理，不代表已接受执行指令。",
    "audio.barge_in": "音频检测器判定存在打断意图；Runtime 将其交给输出控制。",
    "visual.user_intent": "从用户可见动作或手势中识别到互动意图。",
    "visual.person.appeared": "当前镜头新出现人物，身份可以未知；以 encounter_id 关联后续身份结果。",
    "visual.person.identity_candidate": "得到人物候选身份，尚未确认，不能作为找到指定人物的依据。",
    "visual.person.identity_confirmed": "人脸识别确认人物身份；身份更新不代表再次出现。",
    "visual.scene_event": "感知到物品变化、通路受阻等有意义的场景事实。",
    "device.state_changed": "外部设备连接、身体、感知可用性、故障或恢复发生变化。",
    "device.capabilities_changed": "设备注册或更新了提供给 Agent 的工具、媒体或能力声明。",
}
VISUAL_EVENTS = tuple(name for name in EXTERNAL_EVENTS if name.startswith("visual."))
INTERNAL_EVENTS = {
    "task.state_changed": "Task 创建、运行、暂停、恢复、结束或暂停原因变化。",
    "task.execution_changed": "Task 当前工具或执行阶段变化。",
    "output.state_changed": "输出进入生成、播放、中断、结束等状态，或静音状态改变。",
    "runtime.issue": "Runtime 内部服务故障或恢复；不承载外部设备状态。",
    "scheduling.review": "关注条件或复检时间满足；供接收方重新决策。",
    "memory.changed": "记忆或摘要已更新；更新后续上下文，不触发 brain。",
}
DEFAULT_EVENTS = {**EXTERNAL_EVENTS, **INTERNAL_EVENTS}
RETIRED_EVENTS = frozenset({"content.changed", "content.timeline", "content.summary", "timeline.sealed",
    "input.observed", "input.visual_annotation", "content.plan", "content.mission", "content.reminder",
    "content.presence", "execution.tool", "execution.output", "scheduling.changed",
    "input.changed", "input.task", "visual.intent", "content.task", "execution.task", "content.state", "state.issue"})
