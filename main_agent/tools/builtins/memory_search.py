# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Unified object/person/place retrieval tool."""
from __future__ import annotations

from main_agent.memory.contracts import MemorySearchPort
from ..contracts import InvocationContext, ToolCall, ToolSpec


MEMORY_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "memory_search",
        "description": (
            "查询物品记忆、人物记忆和近期片段，或某地点记录过的物品。"
            "object/person/place/query 最多传一个，也可以只传 time；不接受空请求。object/person/query 为非空字符串。"
            "query 对历史 chunks 做 embedding 相似度检索，可结合 time；只传 time 时按事件时间倒序返回 chunks。"
            "回忆刚刚发生或听到的内容可只传对应 time；有具体主题时传 query。物品描述可含颜色外观，不按地点筛选。"
            "place 优先提供坐标对象，也可传地点名称。坐标以米计，radius_m 默认1.5米，距离包含边界。"
            "坐标对象附带 name 时以坐标为准；按同地图同坐标系的机器人观察位置检索，不代表物品精确位置。"
            "time 可选，start/end 使用带时区的 ISO 8601 时间，范围包含起点、不包含终点。"
            "省略起点不限起点，省略终点截止请求时刻。历史命中不表示当前仍在场。"
            "物品和地点结果是当前保留快照，time 筛选最近保存的证据时间；过去位置变化请用 query/time 查询 chunks。"
            "人物事实始终完整返回，time 只筛选人物 chunks，不筛选人物事实。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "历史片段的语义查询，例如项目延期的原因"},
                "object": {"type": "string", "minLength": 1, "description": "物品名称或描述，例如绿色本子"},
                "person": {"type": "string", "minLength": 1, "description": "人物姓名"},
                "place": {"description": "优先提供坐标；也支持地点名称或别名", "oneOf": [
                    {"type": "string", "minLength": 1},
                    {"type": "object", "required": ["x", "y"], "properties": {
                        "x": {"type": "number", "description": "观察位置 x，单位米"},
                        "y": {"type": "number", "description": "观察位置 y，单位米"},
                        "radius_m": {"type": "number", "exclusiveMinimum": 0, "default": 1.5},
                        "map_id": {"type": "string", "minLength": 1,
                                   "description": "默认当前配置地图；未配置地图时必填"},
                        "coordinate_frame": {"type": "string", "minLength": 1, "default": "map"},
                        "name": {"type": "string", "minLength": 1, "description": "可选地点说明，不用于过滤"},
                    }, "additionalProperties": False},
                ]},
                "include_images": {
                    "type": "boolean",
                    "description": (
                        "仅用于 object/place 物品查询，控制是否附带本次查询的历史图片。"
                        "省略或为 true 时自动尝试附图。"
                        "根据本次问题和已有证据选择：仅需文字记录且无需视觉核对时设为 false；"
                        "需要核对外观、区分候选物品或判断同帧空间关系时保留附图。"
                        "false 会跳过本次图片读取与附加，不移除上下文中已有的图片。"
                    ),
                },
                "time": {"type": "object", "minProperties": 1, "properties": {
                    "start": {"type": "string", "format": "date-time"},
                    "end": {"type": "string", "format": "date-time"},
                }, "additionalProperties": False},
            },
            "anyOf": [
                {"required": ["object"]}, {"required": ["place"]},
                {"not": {"required": ["include_images"]}},
            ],
            "oneOf": [
                {"required": [key], "not": {"anyOf": [
                    {"required": [other]} for other in ("object", "person", "place", "query") if other != key
                ]}} for key in ("object", "person", "place", "query")
            ] + [{"required": ["time"], "not": {"anyOf": [
                {"required": [key]} for key in ("object", "person", "place", "query")
            ]}}],
            "additionalProperties": False,
        },
    },
}


def memory_search_tool(service: MemorySearchPort) -> ToolSpec:
    async def invoke(call: ToolCall, context: InvocationContext):
        return await service.search(call.arguments)

    return ToolSpec(name="memory_search", effect="read", schema=MEMORY_SEARCH_SCHEMA,
                    handler=invoke, scopes=frozenset({"interaction", "task"}),
                    timeout_sec=service.timeout_sec + 1)
