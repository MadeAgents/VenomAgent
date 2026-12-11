# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from typing import Any

from providers.llm.streaming import collect_stream

from main_agent.tools import ToolRegistry

from .context import InteractionContext


class InteractionDecisionEngine:
    """Assemble native model calls; Runtime Control owns tool execution."""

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
        self._max_tokens = int(os.environ.get("BRAIN_INTERACTION_MAX_TOKENS", "1024"))
        if self._max_tokens <= 0:
            raise ValueError("BRAIN_INTERACTION_MAX_TOKENS must be positive")
        self.streaming_enabled = (
            getattr(llm_client, "supports_tool_streaming", False) is True
            and os.environ.get("BRAIN_LLM_STREAM_ENABLED", "1").lower() not in {"0", "false", "off"}
        )

    async def decide(
        self, context: InteractionContext, *,
        on_speech_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> Any:
        allowed = self._allowed_tools
        if context.final_answer_only:
            allowed = frozenset({"speak"}) if allowed is None else allowed & {"speak"}
        options = dict(
            tools=_schemas(self._registry, "interaction", allowed),
            # Runtime executes native tools only; bare assistant text becomes
            # silent. Require an action (including silent) to avoid dropping
            # answers rendered as prose such as "speak: ...".
            tool_choice="required",
            temperature=0.3,
            max_tokens=self._max_tokens,
            thinking=False,
            extra={"parallel_tool_calls": True},
        )
        if self.streaming_enabled:
            return await collect_stream(
                self._llm, list(context.messages), on_speech_delta=on_speech_delta, **options,
            )
        return await self._llm.chat(messages=list(context.messages), **options)


def _schemas(
    registry: ToolRegistry,
    scope: str,
    allowed: frozenset[str] | None,
) -> tuple[dict, ...]:
    specs = registry.specs_for(scope)  # type: ignore[arg-type]
    return tuple(
        spec.schema_for(scope) for spec in specs
        if allowed is None or spec.name in allowed
    )
