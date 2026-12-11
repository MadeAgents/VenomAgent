# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


SkillScope = Literal["interaction", "task"]


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    instructions: str
    scopes: frozenset[SkillScope]
    version: str = "1"
    provider_id: str = "builtin"

    def __post_init__(self) -> None:
        if not self.name or ":" not in self.name:
            raise ValueError("Skill name must be namespaced, e.g. builtin:visual_clip")
        if not self.description.strip():
            raise ValueError("Skill description is required")
        if len(self.description) > 240:
            raise ValueError("Skill description must not exceed 240 characters")
        if not self.instructions.strip():
            raise ValueError("Skill instructions are required")
        if len(self.instructions) > 32_000:
            raise ValueError("Skill instructions must not exceed 32000 characters")
        if not self.scopes:
            raise ValueError("Skill requires at least one scope")
        if not self.scopes <= {"interaction", "task"}:
            raise ValueError("Skill scopes must be interaction and/or task")
