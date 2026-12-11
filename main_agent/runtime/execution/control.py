# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from main_agent.tools import InvocationContext, ToolCall, ToolResult, ToolsRuntime
from main_agent.runtime.content.memory.tools import ToolHistory


@dataclass(frozen=True)
class BrainOutput:
    text: str
    tool_calls: tuple[ToolCall, ...]


@dataclass(frozen=True)
class ControlOutcome:
    output: BrainOutput
    results: tuple[ToolResult, ...]


def parse_llm_response(response: Any) -> BrainOutput:
    """Normalize provider output while preserving every model action."""

    calls: list[ToolCall] = []
    for raw in getattr(response, "tool_calls", ()) or ():
        name = str(getattr(raw, "name", "") or "").strip()
        arguments = getattr(raw, "arguments", {}) or {}
        if not name:
            raise ValueError("LLM tool call is missing name")
        if not isinstance(arguments, dict):
            raise ValueError(f"Tool call {name} arguments must be an object")
        calls.append(ToolCall(
            id=str(getattr(raw, "id", "") or "").strip() or f"call_{uuid4().hex[:12]}",
            name=name,
            arguments=dict(arguments),
        ))
    return BrainOutput(
        text=str(getattr(response, "text", "") or "").strip(),
        tool_calls=tuple(calls),
    )


class RuntimeControl:
    """Parse Brain output, execute named tools, and route results back."""

    def __init__(self, tools: ToolsRuntime, *, event_sink: Any | None = None) -> None:
        self._tools = tools
        self._tools.late_result_sink = self.record_late_result
        self._event_sink = event_sink
        self._result_transform: Any | None = None
        self._turn_effects: dict[tuple, Any] = {}
        self.history = ToolHistory()

    def set_event_sink(self, event_sink: Any | None) -> None:
        self._event_sink = event_sink

    async def record_late_result(self, call: ToolCall, result: ToolResult, context: InvocationContext) -> None:
        # Preserve what physically finished without feeding a cancelled decision
        # or reactivating the task that originally submitted it.
        await self._emit("tool_result", context, call=call, result=result, late=True)

    def set_result_transform(self, transform: Any) -> None:
        self._result_transform = transform

    async def handle_response(
        self,
        response: Any,
        context: InvocationContext,
    ) -> ControlOutcome:
        return await self.handle_output(parse_llm_response(response), context)

    async def execute(self, call: ToolCall, context: InvocationContext) -> ToolResult:
        outcome = await self.handle_output(BrainOutput(text="", tool_calls=(call,)), context)
        return outcome.results[0]

    async def handle_output(
        self,
        output: BrainOutput,
        context: InvocationContext,
        *,
        streamed_results: dict[str, ToolResult] | None = None,
    ) -> ControlOutcome:
        results: dict[int, ToolResult] = {}
        key = (context.scope, context.task_id, context.session_id)
        indexed_calls = list(enumerate(output.tool_calls))
        stops_playback = context.scope == "interaction" and any(
            call.name == "stop" for call in output.tool_calls
        )
        if context.scope == "interaction":
            # Interruptions must not wait behind speech submission. Stable
            # ordering preserves the model's order among management calls.
            def priority(item: tuple[int, ToolCall]) -> int:
                call = item[1]
                if call.name == "stop":
                    return 0
                if call.name == "task_manage" and (
                    call.arguments.get("action") in {"cancel", "pause"}
                    or (call.arguments.get("action") == "supplement" and call.arguments.get("interrupt") is True)
                ):
                    return 1
                return 2 if call.name == "speak" else 3

            indexed_calls.sort(key=priority)
        for index, call in indexed_calls:
            if self._tools.is_cancelled(context):
                results[index] = ToolResult(call.id, "cancelled", "execution was interrupted")
                continue
            started = time.perf_counter()
            # Stop interrupts speech submitted while the model was streaming.
            # Its acknowledgement must be dispatched again after the stop.
            already_dispatched = bool(streamed_results and call.id in streamed_results
                                      and not (stops_playback and call.name == "speak"))
            await self._emit("tool_started", context, call=call, already_dispatched=already_dispatched)
            # A cognitive continuation must not create the same task twice.
            effect_key = (context.session_id, context.scope, context.task_id, context.turn_id,
                          call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
            remembered = self._turn_effects.get(effect_key) if context.turn_id and call.name == "task_create" else None
            if already_dispatched:
                # Speech was already dispatched while the native arguments
                # arrived. Record its tool result exactly once, without replay.
                result = streamed_results[call.id]
            elif remembered is not None:
                result = ToolResult(call.id, "completed", remembered)
            else:
                try:
                    result = await self._tools.execute(call, context)
                except asyncio.CancelledError:
                    result = ToolResult(call.id, "cancelled", "execution was interrupted")
                    if context.record_history:
                        self.history.append(context, call, result)
                    await self._emit("tool_completed", context, call=call, result=result,
                                     duration_ms=(time.perf_counter() - started) * 1000)
                    raise
            if callable(self._result_transform):
                result = self._result_transform(call, result, context)
                if inspect.isawaitable(result):
                    result = await result
            if context.turn_id and call.name == "task_create" and result.status == "completed" and isinstance(result.content, dict) and result.content.get("id"):
                self._turn_effects[effect_key] = result.content
                while len(self._turn_effects) > 64:
                    self._turn_effects.pop(next(iter(self._turn_effects)))
            duration_ms = (time.perf_counter() - started) * 1000
            results[index] = result
            if context.record_history:
                self.history.append(context, call, result)
            await self._emit(
                "tool_completed",
                context,
                call=call,
                result=result,
                duration_ms=duration_ms,
                already_dispatched=already_dispatched,
            )
        # A silent tool call is the authoritative decision for this turn.
        # Providers may still attach explanatory assistant text alongside the
        # call; that text is deliberation, not an utterance, and must not enter
        # the runtime timeline as ``brain_text`` dialogue evidence.
        has_silent_call = any(call.name == "silent" for call in output.tool_calls)
        if output.text and not has_silent_call and not self._tools.is_cancelled(context):
            await self._emit("brain_text", context, text=output.text)
        return ControlOutcome(output=output, results=tuple(
            results[index] for index in range(len(output.tool_calls))
        ))

    def results_for(
        self,
        scope: str,
        *,
        task_id: str = "",
        session_id: str = "",
    ) -> tuple[tuple[ToolCall, ToolResult], ...]:
        return self.history.results_for(scope, task_id=task_id, session_id=session_id)

    def drop_results(self, scope: str, *, task_id: str = "") -> None:
        self.history.drop(scope, task_id=task_id)

    def cancel(self, context: InvocationContext) -> int:
        return self._tools.cancel_scope(context)

    def is_current_execution(self, context: InvocationContext) -> bool:
        return self._tools.is_current_execution(context)

    def snapshot(self) -> dict[str, Any]:
        return {
            **self._tools.snapshot(),
            "result_streams": len(self.history.records),
            "result_count": sum(len(items) for items in self.history.records.values()),
        }

    async def _emit(
        self,
        kind: str,
        context: InvocationContext,
        *,
        call: ToolCall | None = None,
        result: ToolResult | None = None,
        text: str = "",
        duration_ms: float | None = None,
        already_dispatched: bool = False,
        late: bool = False,
    ) -> None:
        if not callable(self._event_sink):
            return
        payload = {
            "kind": kind,
            "scope": context.scope,
            "task_id": context.task_id,
            "turn_id": context.turn_id,
            "session_id": context.session_id,
            "timestamp_ms": int(time.time() * 1000),
            "text": text,
            "call": call,
            "result": result,
            "duration_ms": duration_ms,
            "record_history": context.record_history,
            "already_dispatched": already_dispatched,
            "late": late,
            "effect": (spec.effect if call is not None
                       and (spec := self._tools.registry.resolve(context.scope, call.name)) else "internal"),
        }
        value = self._event_sink(payload)
        if inspect.isawaitable(value):
            await value
