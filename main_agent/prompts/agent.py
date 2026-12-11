# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Read-only Agent settings, loaded once and rendered once per selection."""
from __future__ import annotations

from functools import lru_cache

from .manager import get_prompt_manager
from .profiles import resolve_brain_prompt_file
from main_agent.runtime.content.agent.settings import AgentPrompt, AGENT_PARTS, DEFAULT_AGENT_PARTS


@lru_cache(maxsize=16)
def _load_agent_prompt(file: str) -> AgentPrompt:
    definition = get_prompt_manager().load("agent", "agent.yaml")
    profile = definition.get("profiles", {}).get(file, {})
    return AgentPrompt({key: profile.get(key, definition[key]) for key in AGENT_PARTS})


def get_agent_prompt() -> AgentPrompt:
    return _load_agent_prompt(resolve_brain_prompt_file())


@lru_cache(maxsize=64)
def compose_system(functional: str, shared: str) -> str:
    return "\n\n".join(part for part in (shared, functional) if part)
