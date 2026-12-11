# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from main_agent.memory.notes import validate_note
from main_agent.runtime.content.work.task_notes import MAX_TASK_NOTE_CHARS
from ..contracts import ToolSpec

TAKE_NOTE_SCHEMA = {"type": "function", "function": {
    "name": "take_note",
    "description": "保存用户明确要求记住的内容。fact 保存普通文字事实；object 保存独立物品记录。只在 persisted=true 时确认已记住。不要保存待办或启动任务。物品描述和指代由你核对，不会再调用模型规划。",
    "parameters": {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["fact", "object"]},
        "text": {"type": "string", "minLength": 1},
        "object": {"type": "object", "properties": {
            "category": {"type": "string", "minLength": 1},
            "description": {"type": "string", "minLength": 1, "description": "简短外观描述，唯一目标不明确时先询问用户"},
            "source_kind": {"type": "string", "enum": ["visual", "user_statement"], "description": "依赖原话时刻图片识别的物品用 visual；纯文字告知用 user_statement，不附图、不声称看见"},
            "location_text": {"type": ["string", "null"]},
            "owner_subject_id": {"type": ["string", "null"], "description": "仅用户明确声明归属时填写已知 canonical subject ID；不能填名字、person ID 或猜测说话者"},
            "owner_name": {"type": ["string", "null"], "description": "所有者姓名或称呼，仅根据明确归属声明中的名字或已确认身份填写。只有名字时可单独保存，owner_subject_id 留空；不能按名字猜身份 ID，两者都有时必须指向同一人"}
        }, "required": ["category", "description", "source_kind"], "additionalProperties": False}
    }, "required": ["kind"], "oneOf": [
        {"properties": {"kind": {"const": "fact"}}, "required": ["text"], "not": {"required": ["object"]}},
        {"properties": {"kind": {"const": "object"}}, "required": ["object"], "not": {"required": ["text"]}}
    ], "additionalProperties": False}}}


TASK_TAKE_NOTE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "take_note",
        "description": (
            "记录本任务后续执行或交接需要的关键信息，供本任务继续使用，例如现场发现、已排查的范围、尚未确认的细节。"
            "写清对象、位置、信息来源和确认程度；未看清或未确认的内容须明确说明，不把猜测、计划或准备做的事写成事实。"
            "已有记录没有变化时不要重复写；步骤规划由 Task Agent 内部维护。"
            "任务笔记不写入长期记忆，也不能代替新的观察。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_TASK_NOTE_CHARS,
                    "description": "一条简短的任务笔记，写明关键发现、依据和仍未确认之处。",
                },
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    },
}


def take_note_tool(memory, *, task_board=None, timeout_sec=45.0):
    async def invoke(call, context):
        if context.scope == "task":
            text = str(call.arguments.get("text") or "").strip()
            if not text:
                raise ValueError("take_note text must not be empty")
            if task_board is None or not context.task_id:
                raise RuntimeError("当前没有可记录笔记的任务")
            note = await task_board.add_note(context.task_id, text, session_id=context.session_id)
            return {"status": "recorded", "scope": "task", "task_id": context.task_id,
                    "note_id": note.id, "text": note.text}
        validate_note(call.arguments)
        return await memory.save_note(call.arguments, context)
    return ToolSpec(name="take_note", schema=TASK_TAKE_NOTE_SCHEMA, handler=invoke,
                    scopes=frozenset({"interaction", "task"}),
                    scope_schemas={"interaction": TAKE_NOTE_SCHEMA}, timeout_sec=timeout_sec)
