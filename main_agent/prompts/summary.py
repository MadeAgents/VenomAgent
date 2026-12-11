# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Load complete summary templates for runtime memory profiles."""
from __future__ import annotations

from typing import Any

from .manager import get_prompt_manager


SUMMARY_PROMPT_FILE = "summary.yaml"


def summary_prompt_text(section: str | tuple[str, ...]) -> str:
    return str(get_prompt_manager().render_section(
        "summary", section, file=SUMMARY_PROMPT_FILE,
    )).strip()


def render_summary_profile(file: str, **variables: Any) -> dict[str, Any]:
    """Load one complete task; configuration errors must not select another prompt."""
    from config import embodiment_id

    mode = "robot-mobile" if embodiment_id() == "robot-mobile" else "browser"
    variables.setdefault("robot_mobile", mode == "robot-mobile")
    variables.setdefault("force_new", False)
    manager = get_prompt_manager()
    if file == SUMMARY_PROMPT_FILE:
        rendered = manager.render_section("summary", ("profiles", mode), file=file, **variables)
    else:
        rendered = manager.render("segment_summary", file=file, **variables)
    task = rendered.get("task_user")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"Summary profile {file!r} requires a non-empty task_user")
    return rendered
