# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from main_agent.prompts import gate_system, gate_user
from providers.llm import LLMMessage

GATE_TIMEOUT_SEC = 1.0
GATE_ACTIONS = ("submit", "defer", "drop")


class InputGate:
    """Fast semantic router in front of the interaction decision brain.

    A single tool-free LLM call classifies input arriving while busy:
    submit (interrupt), defer (park), or drop (ignore background speech).
    Any failure or timeout degrades to defer — a real user
    command may be delayed, never lost. Every attempt is reported through
    ``on_result`` so the gate's behavior lands in the logs.
    """

    def __init__(self, llm_client: Any, *, timeout_sec: float = GATE_TIMEOUT_SEC) -> None:
        self._llm = llm_client
        self._timeout = max(0.1, float(timeout_sec))

    async def route(
        self,
        text: str,
        *,
        busy: str = "",
        deferred: tuple[str, ...] = (),
        scene: str = "",
        recent: str = "",
        on_result: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        """Return submit, defer or drop; failures still defer."""

        started = asyncio.get_running_loop().time()
        # The copy lives in main_agent/prompts/input_gate.yaml. The busy
        # string arrives self-labelled (正在处理：…/执行任务：…) from the
        # interaction service; idle must be explicit, not inferred from a
        # missing line. scene/recent are optional evidence lines — absent
        # sources just drop their line.
        messages = [
            LLMMessage(role="system", content=gate_system()),
            LLMMessage(
                role="user",
                content=gate_user(
                    text=text,
                    busy=busy,
                    deferred=deferred,
                    scene=scene,
                    recent=recent,
                ),
            ),
        ]
        record: dict[str, Any] = {
            "text": text,
            "busy": busy,
            "deferred": list(deferred),
            "scene": scene,
            "recent": recent,
            "messages": messages,
        }
        try:
            action, response_text = await asyncio.wait_for(
                self._ask(messages),
                timeout=self._timeout,
            )
        except Exception as exc:
            record.update(
                action="defer",
                response_text="",
                error="timeout" if isinstance(exc, asyncio.TimeoutError) else str(exc) or "error",
                latency_ms=round((asyncio.get_running_loop().time() - started) * 1000),
            )
            _notify(on_result, record)
            return "defer"
        record.update(
            action=action,
            response_text=response_text,
            latency_ms=round((asyncio.get_running_loop().time() - started) * 1000),
        )
        _notify(on_result, record)
        return action

    async def _ask(self, messages: list[LLMMessage]) -> tuple[str, str]:
        try:
            response = await self._llm.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=8,
                thinking=False,
            )
        except TypeError:
            # Client without the extended kwargs: minimal signature.
            response = await self._llm.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=8,
            )
        raw = str(getattr(response, "text", "") or "")
        return _parse_action(raw), raw


def _notify(on_result: Callable[[dict[str, Any]], None] | None, record: dict[str, Any]) -> None:
    if on_result is None:
        return
    try:
        on_result(record)
    except Exception:
        pass


def _parse_action(text: str) -> str:
    value = str(text or "").strip().strip('"').strip("'").lower()
    for action in GATE_ACTIONS:
        if action in value:
            return action
    return "defer"
