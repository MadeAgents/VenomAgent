---
name: face-uwb
description: 执行一次回复前转身。任务要求加载 builtin:face_uwb 时使用。
metadata:
  venom_name: builtin:face_uwb
---

# 正对 UWB

调用一次 robot_execute，代码包含 move_base.turn。不要自己计算最终角度，运行时会用最新 UWB 改写转向参数。
不要前进，不要连续修正，不要说话。
成功则立刻 task_complete；失败或无法转向则 task_fail。
