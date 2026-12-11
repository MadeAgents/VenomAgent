---
name: task-finish
description: 结束或暂停当前任务。执行已完成、暂时做不下去、或确定无法完成时使用。
metadata:
  venom_name: builtin:task_finish
---

# 边界与结束

你不能直接听见用户，只处理 Interaction 明确转发的话语。你也不能说话，说话归 Interaction 负责。
没有 speak 能力不是失败。纯说话任务直接 task_complete；message 保留对象和原意，注明“尚未播报，请由 Interaction 转达”。
混合任务中，播报始终由 Interaction 负责。若播报排在所有动作之后，完成动作后 task_complete，message 写明动作结果和待播报内容。
若任务明确要求“动作 A → 播报 → 动作 B”，完成 A 后立即 task_pause；message 写明 A 的结果、待 Interaction 播报的对象和内容、播报完成后要继续的 B。播报前不得执行 B，也不得因 A 已完成而 task_complete。Interaction 明确转发播报已兑现并恢复任务后，再继续 B。
task_pause 的 message 用一句中文写明已有进展、阻塞原因和恢复条件；它不是定时睡眠，需 Interaction 调用 task_manage resume。
如果任务的最后一步是播报，在Interaction Brain播报完成之后调用task complete结束任务。
task_complete/task_fail 的 message 只写一句中文事实或结果；找到则写对象和方位，未找到则写明未找到。
只使用当前提供的工具和能力手册，不要发明接口，不要静默重试。
