# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Portable external action contracts; an environment binds their implementations."""
from __future__ import annotations

from ..contracts import ToolSpec


def environment_tools() -> tuple[ToolSpec, ...]:
    definitions = (
        ("move", "移动到环境提供的目的地引用。", {"destination": {"type": "string"}}, ["destination"]),
        ("orient", "将受控主体朝向环境提供的目标引用。", {"target": {"type": "string"}}, ["target"]),
        ("interact", "对环境对象执行一次明确操作；操作名和参数由环境内容说明。", {
            "target": {"type": "string"}, "operation": {"type": "string"},
            "arguments": {"type": "object"}}, ["target", "operation"]),
    )
    return tuple(ToolSpec(name, {"type": "function", "function": {
        "name": name, "description": description, "parameters": {"type": "object",
        "properties": properties, "required": required, "additionalProperties": False}}},
        None, frozenset({"task"}), effect="external")
        for name, description, properties, required in definitions)
