# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Read-only discovery, subscriptions and event declarations; no generic content writes."""
from __future__ import annotations

from ..contracts import ToolSpec


def runtime_tools(runtime_provider):
    definitions = (
        ("catalog_list", "列出内容或事件目录；kind=tool 查询工具及参数。implemented 表示设备或 Agent 已提供实现，false 时不要调用或为此创建任务；via_task=true 交给 Task 执行，false 可由 Interaction 直接调用。不确定能力时查询，query 按名称或说明筛选。省略 kind 保持查询内容和事件。", {
            "kind": {"type": "string", "enum": ["content", "event", "tool"]}, "query": {"type": "string"}}, []),
        ("subscription_update", "事件订阅决定触发时机。内置内容为 agent、perception、state、work、memory 五区；options.include 选择区内字段，省略则包含全部；媒体参数填 options.frames/audio，记忆查询填 options.long_term。内容更新本身不触发推理。", {
            "kind": {"type": "string", "enum": ["content", "event"]}, "name": {"type": "string"},
            "action": {"type": "string", "enum": ["subscribe", "unsubscribe"]}, "options": {"type": "object"}}, ["kind", "name"]),
        ("event_register", "先声明自定义事件的发生原因、期望用途及对象载荷 schema，其他 owner 才能发现和订阅。", {
            "name": {"type": "string"}, "description": {"type": "string"}, "schema": {"type": "object"}}, ["name", "description", "schema"]),
        ("event_publish", "发布已登记的自定义语义事件；内置事实通过已有业务工具产生。", {
            "name": {"type": "string"}, "data": {"type": "object"}}, ["name", "data"]),
    )
    specs = []
    for name, description, properties, required in definitions:
        async def invoke(call, context, operation=name):
            runtime = runtime_provider()
            if runtime is None or runtime._closed:
                raise RuntimeError("Runtime is not running")
            arguments = dict(call.arguments)
            if operation in {"subscription_update", "event_publish"}:
                arguments["context"] = context
            return getattr(runtime, operation)(**arguments)
        specs.append(ToolSpec(name, {"type": "function", "function": {"name": name,
            "description": description, "parameters": {"type": "object", "properties": properties,
            "required": required, "additionalProperties": False}}}, invoke,
            frozenset({"interaction", "task"}), effect="read" if name == "catalog_list" else "internal"))
    return tuple(specs)
