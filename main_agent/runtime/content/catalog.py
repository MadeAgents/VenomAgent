# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from .agent.settings import AGENT_PARTS

CONTENT_PARTS = {
    "perception": ("inputs", "frames", "audio", "presence"),
    "state": ("body", "availability", "issues", "listening", "emotion", "actions", "output"),
    "work": ("missions", "tasks", "plans", "reminders", "todo"),
    "memory": ("timeline", "summaries", "long_term"),
}
CONTENT_DESCRIPTIONS = {
    "agent": "只读 Agent 设定：identity、personality、duties、constraints；按 include 选择，组装进本脑 system。",
    "perception": "外部输入与感知：inputs、frames、audio、presence。",
    "state": "当前自身状态：body、availability、issues、listening、emotion、actions、output；播报与正式交付统一归 output。",
    "work": "目标与工作进展：missions、tasks、plans、reminders、todo；Todo 是建议，不代表已创建任务。",
    "memory": "历史与记忆：timeline、summaries、long_term；覆盖关系由内部上下文管理。",
}
_MEDIA_OPTIONS = {"count": {"type": "integer", "minimum": 0},
    "max_age_ms": {"type": "integer", "minimum": 0}, "source_id": {"type": "string"},
    "anchor_timestamp_ms": {"type": "integer", "minimum": 0}}
CONTENT_OPTIONS = {
    name: {"include": {"type": "array", "items": {"type": "string", "enum": list(parts)}},
        **({"frames": {"type": "object", "properties": _MEDIA_OPTIONS, "additionalProperties": False},
            "audio": {"type": "object", "properties": {k: v for k, v in _MEDIA_OPTIONS.items() if k != "source_id"}, "additionalProperties": False}} if name == "perception" else {}),
        **({"long_term": {"type": "object", "properties": {"query": {"type": "string"}}, "additionalProperties": False},
            "timeline": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 0}}, "additionalProperties": False}} if name == "memory" else {})}
    for name, parts in CONTENT_PARTS.items()
}
CONTENT_OPTIONS["agent"] = {
    "include": {"type": "array", "items": {"type": "string",
        "enum": list(AGENT_PARTS)}},
}
