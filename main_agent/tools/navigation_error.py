# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Translate a robot navigation fault for the task brain."""

from __future__ import annotations

import re
from typing import Any

from main_agent.contracts import ToolResult
NAVIGATION_STUCK_MESSAGE = (
    "目前导航过程中遇到不可绕过的障碍物，请根据当前画面判断是否存在障碍物，"
    "可以重试或者结束任务并寻求人帮助。"
)


def task_tool_error(tool_name: str, arguments: dict[str, Any], result: ToolResult) -> str:
    """Keep other device failures intact; only rewrite a failed nav stuck result."""

    original = result.error or result.content or result.status
    code = str(arguments.get("code") or "")
    if tool_name != "robot_execute" or not re.search(r"\bslam_nav\.", code):
        return original
    if result.status == "completed":
        return original
    if _contains_stuck(result.error) or _contains_stuck(result.details):
        return NAVIGATION_STUCK_MESSAGE
    return original


def _contains_stuck(value: Any) -> bool:
    if isinstance(value, str):
        return bool(re.search(r"\bstuck\b", value, re.IGNORECASE))
    if isinstance(value, dict):
        return any(_contains_stuck(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_stuck(item) for item in value)
    return False
