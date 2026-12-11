# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import inspect
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .contracts import InvocationContext, ToolCall, ToolResult, ToolSpec


@dataclass
class _BoundCall:
    call: ToolCall
    context: InvocationContext
    future: asyncio.Future[ToolResult]


class BoundToolProvider:
    """Adapt bound external capabilities to the unified tool execution protocol.

    The runtime registry owns model visibility and execution policy. ToolDispatcher
    retains handler bindings and invocation cancellation, not a second brain
    execution loop. Cancelled calls keep bounded context for their late receipts.
    """

    provider_id = "bound-tools"

    def __init__(self, dispatcher: Any, *, exclude: Iterable[str] = (), format_error=None) -> None:
        self.dispatcher = dispatcher
        self._exclude = frozenset(exclude)
        self._format_error = format_error
        self._pending: dict[str, _BoundCall] = {}
        self._late: OrderedDict[str, _BoundCall] = OrderedDict()
        self._settled: OrderedDict[str, None] = OrderedDict()
        self.late_result_sink = None

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(ToolSpec(
            name=binding.spec.name, schema=binding.spec.model_schema, handler=self.execute,
            scopes=binding.spec.scopes, timeout_sec=max(0.001, binding.spec.timeout_ms / 1000),
            provider_id=self.provider_id, effect=getattr(binding.spec, "effect", "external"),
            moves_body=bool(binding.spec.moves_body),
        ) for binding in self.dispatcher.bindings.all() if binding.spec.name not in self._exclude)

    async def execute(self, call: ToolCall, context: InvocationContext) -> ToolResult:
        future = asyncio.get_running_loop().create_future()
        pending = _BoundCall(call, context, future)
        self._pending[call.id] = pending
        try:
            dispatch = self.dispatcher.schedule(call_id=call.id, name=call.name, arguments=call.arguments,
                session_id=context.session_id, timestamp_ms=int(time.time() * 1000))
            if dispatch.status != "accepted":
                self._pending.pop(call.id, None)
                return ToolResult(call.id, "failed", dispatch.reason or dispatch.status)
            # Cancelling the model's wait must not erase the physical receipt.
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            if self._pending.pop(call.id, None) is not None:
                self._late[call.id] = pending
                while len(self._late) > 256:
                    self._late.popitem(last=False)
                future.cancel()
            elif future.done() and not future.cancelled():
                # The transport settled just before cancellation reached this wait.
                await self._record_late(pending, future.result())
            self.dispatcher.cancel_call(call.id, "tool_cancelled")
            raise
        except Exception:
            self._pending.pop(call.id, None)
            future.cancel()
            raise

    async def accept_result(self, result: Any) -> bool:
        pending = self._pending.pop(result.call_id, None)
        late = pending is None
        if late:
            pending = self._late.pop(result.call_id, None)
        if pending is None:
            return result.call_id in self._settled
        self._settled[result.call_id] = None
        while len(self._settled) > 256:
            self._settled.popitem(last=False)
        status = "completed" if result.status == "completed" else "cancelled" if result.status == "cancelled" else "failed"
        content = result.content or result.details
        if status == "failed":
            content = (self._format_error(pending.call.name, pending.call.arguments, result)
                       if self._format_error else result.error or content or result.status)
        receipt = ToolResult(pending.call.id, status, content)
        if late or pending.future.done():
            await self._record_late(pending, receipt)
        else:
            pending.future.set_result(receipt)
        return True

    async def _record_late(self, pending: _BoundCall, result: ToolResult) -> None:
        if self.late_result_sink is not None:
            value = self.late_result_sink(pending.call, result, pending.context)
            if inspect.isawaitable(value):
                await value

    def close(self) -> None:
        for pending in self._pending.values():
            pending.future.cancel()
        self._pending.clear()
        self._late.clear()
        self._settled.clear()
