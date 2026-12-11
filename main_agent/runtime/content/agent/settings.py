# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Immutable Agent identity, personality, duties and constraints."""
from functools import lru_cache
from types import MappingProxyType

AGENT_PARTS = ("identity", "personality", "duties", "constraints")
DEFAULT_AGENT_PARTS = {
    "interaction": AGENT_PARTS,
    "todo": ("duties", "constraints"),
    "task": ("identity", "constraints"),
    "visual": ("duties", "constraints"),
}
_HEADINGS = ("身份", "性格", "整体职责", "共同限制")


class AgentPrompt:
    def __init__(self, parts=None) -> None:
        self._parts = MappingProxyType({key: str((parts or {}).get(key, "")).strip() for key in AGENT_PARTS})

    @lru_cache(maxsize=16)
    def select(self, include: tuple[str, ...] = AGENT_PARTS):
        if any(key not in AGENT_PARTS for key in include):
            raise ValueError("Unknown Agent settings section")
        return MappingProxyType({key: self._parts[key] for key in AGENT_PARTS if key in include})

    @lru_cache(maxsize=16)
    def render(self, include: tuple[str, ...] = AGENT_PARTS) -> str:
        selected = self.select(include)
        blocks = [f"## {heading}\n{selected[key]}" for key, heading in zip(AGENT_PARTS, _HEADINGS)
                  if selected.get(key)]
        if not blocks:
            return ""
        return ("# 共享 Agent 设定\n"
                "整体职责由各脑分工协作完成，仅作为本脑职责范围内的工作依据；"
                "不扩展本脑的执行权限，不改变本脑的工具和输出协议。\n\n" + "\n\n".join(blocks))

    def for_scope(self, scope: str, **_) -> str:
        return self.render(DEFAULT_AGENT_PARTS.get(scope, ()))
