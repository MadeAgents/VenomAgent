# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections.abc import Mapping

from .pi_bridge import ResultFrameCache
from .pi_config import PiLlmConfig, PiLlmFiles, render_pi_llm_config, resolve_pi_llm_config
from .pi_runner import PiTaskBrainRunner

__all__ = [
    "PiLlmConfig",
    "PiLlmFiles",
    "PiTaskBrainRunner",
    "ResultFrameCache",
    "render_pi_llm_config",
    "resolve_pi_llm_config",
    "task_agent_enabled",
]


def task_agent_enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return str(values.get("TASK_AGENT") or "").strip().lower() == "pi"
