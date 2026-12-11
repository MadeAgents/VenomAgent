# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from typing import Any

from providers.llm.streaming import collect_stream

from main_agent.tools import ToolRegistry

from .context import TaskBrainContext


TASK_DECISION_MAX_TOKENS = 1024


class TaskDecisionEngine:
    """Assemble task model calls; Runtime Control validates and executes them."""

    def __init__(
        self,
        llm_client: Any,
        registry: ToolRegistry,
        *,
        allowed_tools: frozenset[str] | None = None,
    ) -> None:
        self._llm = llm_client
        self._registry = registry
        self._allowed_tools = allowed_tools
        self.streaming_enabled = (
            getattr(llm_client, "supports_tool_streaming", False) is True
            and os.environ.get("BRAIN_LLM_STREAM_ENABLED", "1").lower() not in {"0", "false", "off"}
        )

    async def decide(self, context: TaskBrainContext) -> Any:
        options = dict(
            tools=tuple(
                spec.schema_for("task")
                for spec in self._registry.specs_for("task")
                if self._allowed_tools is None or spec.name in self._allowed_tools
            ),
            tool_choice="required",
            temperature=0.2,
            max_tokens=TASK_DECISION_MAX_TOKENS,
            thinking=False,
            extra={"parallel_tool_calls": False},
        )
        if self.streaming_enabled:
            return await collect_stream(self._llm, list(context.messages), **options)
        return await self._llm.chat(messages=list(context.messages), **options)

    def visible_tool_names(self) -> tuple[str, ...]:
        return tuple(
            spec.name
            for spec in self._registry.specs_for("task")
            if self._allowed_tools is None or spec.name in self._allowed_tools
        )
