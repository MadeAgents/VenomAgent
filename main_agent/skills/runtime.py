# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .contracts import SkillScope
from .registry import SkillRegistry


def render_skill_catalog(
    registry: SkillRegistry,
    scope: SkillScope,
    *,
    max_chars: int = 6_000,
) -> str:
    specs = registry.specs_for(scope)
    if not specs:
        return ""
    lines = [f"## 可用 Skills（catalog revision {registry.revision}）"]
    shown = 0
    for spec in specs:
        line = f"- {spec.name}：{spec.description.strip()}"
        candidate = "\n".join((*lines, line))
        if len(candidate) > max_chars:
            break
        lines.append(line)
        shown += 1
    if shown < len(specs):
        lines.append(
            f"- 仅展示 {shown}/{len(specs)} 项；用 skill_search 查询其余 Skill。"
        )
    lines.append("需要完整操作规则时，先调用 skill_load；不要根据短描述猜测细节。")
    return "\n".join(lines)

