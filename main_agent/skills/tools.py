# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from main_agent.tools import InvocationContext, ToolCall, ToolSpec

from .contracts import SkillScope, SkillSpec
from .registry import SkillRegistry


def skill_tools(registry: SkillRegistry) -> tuple[ToolSpec, ...]:
    async def search(call: ToolCall, context: InvocationContext) -> Any:
        query = str(call.arguments.get("query") or "").strip()
        limit = min(20, max(1, int(call.arguments.get("limit") or 10)))
        scope = _scope(context)
        specs = registry.search(scope, query, limit=limit)
        payload: dict[str, Any] = {
            "catalog_revision": registry.revision,
            "skills": [_skill_summary(spec) for spec in specs],
        }
        if query and not specs:
            available = registry.specs_for(scope)
            shown = available[:20]
            payload["matched"] = False
            payload["skills"] = [_skill_summary(spec) for spec in shown]
            if not available:
                payload["message"] = "当前没有可调用的手册，不要 skill_load。"
            elif len(available) > len(shown):
                payload["message"] = (
                    "没有命中这个查询。"
                    f"下面列出当前可调用手册中的 {len(shown)} 个，共 {len(available)} 个；"
                    "请从中选择名称再 skill_load。"
                )
            else:
                payload["message"] = (
                    "没有命中这个查询。下面是当前可以调用的全部手册，请从中选择名称再 skill_load。"
                )
        return payload

    async def load(call: ToolCall, context: InvocationContext) -> Any:
        name = str(call.arguments.get("name") or "").strip()
        spec = registry.resolve(_scope(context), name)
        if spec is None:
            return {
                "status": "not_found",
                "name": name,
                "message": "该 Skill 不存在或不属于当前 Brain scope；请查看目录或调用 skill_search。",
            }
        return {
            "status": "loaded",
            "name": spec.name,
            "version": spec.version,
            "provider_id": spec.provider_id,
            "instructions": spec.instructions,
        }

    return (
        ToolSpec(
            name="skill_search",
            effect="read",
            schema={
                "type": "function",
                "function": {
                    "name": "skill_search",
                    "description": "按关键词查询当前 Brain 可用的 Skill 名称和简短描述。没有命中时改为列出当前全部可调用手册；这份列表也是空的，就不要 skill_load。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
            handler=search,
            scopes=frozenset({"task"}),
        ),
        ToolSpec(
            name="skill_load",
            effect="read",
            schema={
                "type": "function",
                "function": {
                    "name": "skill_load",
                    "description": "按完整名称加载一个 Skill 的详细操作规则。",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string", "minLength": 1}},
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                },
            },
            handler=load,
            scopes=frozenset({"task"}),
        ),
    )


def _scope(context: InvocationContext) -> SkillScope:
    return "task" if context.scope == "task" else "interaction"


def _skill_summary(spec: SkillSpec) -> dict[str, str]:
    return {
        "name": spec.name,
        "description": spec.description,
        "version": spec.version,
    }

