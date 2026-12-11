# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Unified prompt entry point for brains, Memory, and persona.

The YAML resources share one cached loader. Native message helpers render text;
summary and profile helpers retain structured sections and source references.
"""
from __future__ import annotations

from typing import Any

from .manager import PROMPTS_DIR, PromptManager, get_prompt_manager
from .agent import get_agent_prompt, compose_system
from .profiles import (
    resolve_brain_prompt_file,
    resolve_summary_prompt_file,
)


def _render(name: str, file: str, section: tuple[str, ...], **variables: Any) -> str:
    return get_prompt_manager().render_text(name, section, file=file, **variables)


def interaction_system() -> str:
    return _render("interaction_brain", "interaction_brain.yaml", ("system",))


def visual_system() -> str:
    return _render("visual_brain", "visual_brain.yaml", ("system",))


def interaction_user(section: str, **variables: Any) -> str:
    return _render("interaction_brain", "interaction_brain.yaml", ("user", section), **variables)


def task_system(*, device_prompt: str = "", capability_prompt: str = "") -> str:
    return _render(
        "task_brain",
        "task_brain.yaml",
        ("system",),
        device_prompt=device_prompt,
        capability_prompt=capability_prompt,
    )


def task_user(section: str, **variables: Any) -> str:
    return _render("task_brain", "task_brain.yaml", ("user", section), **variables)


def task_history_summary(section: str, **variables: Any) -> str:
    return _render("task_brain", "task_brain.yaml", ("history_summary", section), **variables)


def gate_system() -> str:
    """LLM system prompt: option definitions + decision logic + strict output
    format, assembled from the structured input_gate.yaml parts."""

    definition = get_prompt_manager().load("input_gate", "input_gate.yaml")
    criteria = "\n".join(
        f"{key}：{str(value).strip()}" for key, value in definition["criteria"].items()
    )
    return "\n".join(
        part
        for part in (
            str(definition["role"]).strip(),
            criteria,
            str(definition["rules"]).strip(),
            str(definition["answer_format"]).strip(),
        )
        if part
    )


def gate_semantics() -> str:
    """System One instructions: decision logic only. Option definitions live
    in the request's criteria field and the one-word output format is an
    LLM-only concern, so neither belongs here."""

    definition = get_prompt_manager().load("input_gate", "input_gate.yaml")
    return "\n".join(
        part
        for part in (str(definition["role"]).strip(), str(definition["rules"]).strip())
        if part
    )


def gate_criteria() -> dict[str, str]:
    definition = get_prompt_manager().load("input_gate", "input_gate.yaml")
    return {
        str(key): str(value).strip()
        for key, value in definition["criteria"].items()
    }


def gate_user(
    *,
    text: str,
    busy: str = "",
    deferred: tuple[str, ...] = (),
    scene: str = "",
    recent: str = "",
) -> str:
    return _render(
        "input_gate",
        "input_gate.yaml",
        ("user",),
        text=text,
        busy=busy,
        deferred=deferred,
        scene=scene,
        recent=recent,
    )




def common_user(section: str, **variables: Any) -> str:
    return _render(section, "common.yaml", ("user",), **variables)
