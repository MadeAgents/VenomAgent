# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import uuid4

from main_agent.contracts import ControlDispatch, ResultSink, ToolCall, ToolResult, ToolSpec
from utils.error_capture import capture_agent_error
from utils.observer import NoOpTraceObserver, TraceObserver, emit_event

from .bindings import ToolBindings


class ToolDispatcher:
    """Dispatch external capabilities and collect receipts from bound handlers."""

    def __init__(
        self,
        *,
        bindings: ToolBindings | None = None,
        observer: TraceObserver | None = None,
    ) -> None:
        self.bindings = bindings or ToolBindings()
        self._observer = observer or NoOpTraceObserver()
        self._result_sink: ResultSink | None = None
        self._inflight: set[str] = set()
        self._call_owner: dict[str, str] = {}
        # Programmatic awaited calls (ToolDispatcher.call_tool); resolved in
        # _accept_result before the sink so they never double-handle.
        self._waiters: dict[str, asyncio.Future[ToolResult]] = {}
        self._recent_results: dict[str, ToolResult] = {}
        self._counts = {
            "dispatch": 0,
            "accepted": 0,
            "rejected": 0,
            "failed": 0,
            "completed": 0,
            "cancelled": 0,
        }
        self._last_activity_at_ms = 0
        self._last_error_at_ms = 0
        self._last_error = ""
        self._closed = False

    def model_tools(self) -> tuple[dict[str, Any], ...]:
        return self.bindings.model_tools()

    def has_tool(self, name: str) -> bool:
        return self.bindings.resolve(name) is not None

    def tool_spec(self, name: str) -> ToolSpec | None:
        binding = self.bindings.resolve(name)
        return binding.spec if binding is not None else None

    def set_result_sink(self, sink: ResultSink | None) -> None:
        self._result_sink = sink
        for binding in self.bindings.all():
            binding.handler.set_result_sink(self._accept_result if sink is not None else None)

    def schedule(
        self,
        *,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
        session_id: str,
        timestamp_ms: int,
    ) -> ControlDispatch:
        self._counts["dispatch"] += 1
        self._last_activity_at_ms = int(time.time() * 1000)
        if self._closed:
            dispatch = ControlDispatch(status="failed", reason="tool_dispatcher_closed")
            self._record_dispatch(call_id=call_id, name=name, dispatch=dispatch)
            return dispatch
        binding = self.bindings.resolve(name)
        if binding is None:
            dispatch = ControlDispatch(status="rejected", reason="tool_not_registered")
            self._record_dispatch(call_id=call_id, name=name, dispatch=dispatch)
            return dispatch
        call = ToolCall(
            call_id=call_id,
            session_id=session_id,
            name=name,
            arguments=dict(arguments),
            timestamp_ms=timestamp_ms,
        )
        try:
            dispatch = binding.handler.schedule(call)
            self._record_dispatch(call_id=call_id, name=name, dispatch=dispatch)
            return dispatch
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            self._last_error = message
            self._last_error_at_ms = int(time.time() * 1000)
            self._counts["failed"] += 1
            capture_agent_error(
                node="tool_dispatch.dispatch",
                operation=name,
                component="tool_dispatch",
                exc=exc,
                impact="tool_failed",
                call_id=call_id,
                tool_name=name,
            )
            dispatch = ControlDispatch(
                status="failed",
                reason="tool_schedule_failed",
                details={"error": message},
            )
            emit_event(
                "tool_dispatch",
                "dispatch_failed",
                {
                    "call_id": call_id,
                    "tool_name": name,
                    "reason": dispatch.reason,
                    "error": message,
                },
                observer=self._observer,
            )
            return dispatch

    async def call_tool(
        self,
        *,
        name: str,
        arguments: dict[str, Any] | None = None,
        session_id: str,
        timeout_sec: float,
        busy_retry_sec: float = 0.0,
    ) -> ToolResult:
        """Dispatch one tool call programmatically and await its result.

        Unlike ``schedule`` (fire-and-forget for model-driven calls whose
        results flow to the sink), the caller owns the outcome. A rejected
        ``sdk_busy`` dispatch retries until ``busy_retry_sec`` elapses: an
        abort just sent for a running call needs time to free the device's
        concurrency slot. On timeout the device operation keeps running —
        cancelling it would defeat the purpose of a stop.
        """

        deadline = time.monotonic() + max(0.0, busy_retry_sec)
        while True:
            call_id = f"tool_{uuid4().hex[:12]}"
            dispatch = self.schedule(
                call_id=call_id,
                name=name,
                arguments=dict(arguments or {}),
                session_id=session_id,
                timestamp_ms=int(time.time() * 1000),
            )
            if dispatch.status == "accepted":
                future: asyncio.Future[ToolResult] = (
                    asyncio.get_running_loop().create_future()
                )
                self._waiters[call_id] = future
                try:
                    return await asyncio.wait_for(future, timeout=max(0.001, timeout_sec))
                except asyncio.TimeoutError:
                    return ToolResult(
                        call_id=call_id,
                        tool_name=name,
                        status="timeout",
                        session_id=session_id,
                        error=f"{name} did not settle within {timeout_sec:g}s",
                        details=dict(dispatch.details),
                    )
                finally:
                    self._waiters.pop(call_id, None)
            retry = bool(dispatch.reason == "sdk_busy") and time.monotonic() < deadline
            if not retry:
                return ToolResult(
                    call_id=call_id,
                    tool_name=name,
                    status=dispatch.status,
                    session_id=session_id,
                    error=dispatch.reason or dispatch.status,
                    details=dict(dispatch.details),
                )
            await asyncio.sleep(0.05)

    def recent_result(self, call_id: str) -> ToolResult | None:
        """Include late results whose programmatic waiter already timed out."""
        return self._recent_results.get(call_id)

    async def wait_for_recovery(self, outcome: Any) -> bool:
        """Delegate timeout recovery to the host handler, without reissuing a call."""
        if self._closed or not isinstance(outcome, ToolResult) or outcome.status != "timeout":
            return False
        binding = self.bindings.resolve(outcome.tool_name)
        recover = getattr(binding.handler, "wait_for_recovery", None) if binding is not None else None
        return bool(await recover(outcome)) if callable(recover) else False

    def cancel_call(self, call_id: str, reason: str = "") -> bool:
        """Ask the owning handler to abort an in-flight dispatched call.

        Cancellation is advisory: handlers without a device-side abort keep
        their current behaviour, and the aborted call still reports a result
        through the sink when it settles.
        """

        call_id = str(call_id or "").strip()
        name = self._call_owner.get(call_id, "")
        binding = self.bindings.resolve(name) if name else None
        cancel = getattr(getattr(binding, "handler", None), "cancel", None)
        if not callable(cancel):
            return False
        try:
            cancelled = bool(cancel(call_id, reason))
        except Exception:
            return False
        if cancelled:
            emit_event(
                "tool_dispatch",
                "dispatch_cancel_requested",
                {
                    "call_id": call_id,
                    "tool_name": name,
                    "reason": str(reason or "cancelled"),
                },
                observer=self._observer,
            )
        return cancelled

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": "closed" if self._closed else "running",
            "closed": self._closed,
            "inflight_count": len(self._inflight),
            "counts": dict(self._counts),
            "last_activity_at_ms": self._last_activity_at_ms,
            "last_error_at_ms": self._last_error_at_ms,
            "last_error": self._last_error,
            "tools": {
                binding.spec.name: {
                    **self._handler_snapshot(binding.handler),
                    "result_behavior": binding.spec.result_behavior,
                    "scopes": sorted(binding.spec.scopes),
                    "post_action_frame_sync": binding.spec.post_action_frame_sync,
                    "resource_id": binding.spec.resource_id,
                    "affects_resource_id": binding.spec.affects_resource_id,
                }
                for binding in self.bindings.all()
            },
        }

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        handlers = {id(binding.handler): binding.handler for binding in self.bindings.all()}
        if handlers:
            results = await asyncio.gather(
                *(handler.close() for handler in handlers.values()),
                return_exceptions=True,
            )
            for result in results:
                if not isinstance(result, BaseException):
                    continue
                message = str(result) or type(result).__name__
                self._last_error = message
                self._last_error_at_ms = int(time.time() * 1000)
                capture_agent_error(
                    node="tool_dispatch.close",
                    operation="close",
                    component="tool_dispatch",
                    exc=result,
                    impact="shutdown_degraded",
                )

    def _record_dispatch(
        self,
        *,
        call_id: str,
        name: str,
        dispatch: ControlDispatch,
    ) -> None:
        status = str(dispatch.status or "failed")
        if status in self._counts:
            self._counts[status] += 1
        if status == "accepted":
            self._inflight.add(call_id)
            self._call_owner[call_id] = name
        elif status == "failed":
            self._last_error = dispatch.reason or "tool_dispatch_failed"
            self._last_error_at_ms = int(time.time() * 1000)
        event_type = {
            "accepted": "dispatch_started",
            "rejected": "dispatch_rejected",
            "failed": "dispatch_failed",
        }.get(status, "dispatch_completed")
        emit_event(
            "tool_dispatch",
            event_type,
            {
                "call_id": call_id,
                "tool_name": name,
                "status": status,
                "reason": dispatch.reason,
                "details": dispatch.details,
            },
            observer=self._observer,
        )

    async def _accept_result(self, result: ToolResult) -> None:
        self._recent_results[result.call_id] = result
        if len(self._recent_results) > 256:
            self._recent_results.pop(next(iter(self._recent_results)))
        self._last_activity_at_ms = int(time.time() * 1000)
        self._inflight.discard(result.call_id)
        self._call_owner.pop(result.call_id, None)
        waiter = self._waiters.pop(result.call_id, None)
        if waiter is not None and not waiter.done():
            waiter.set_result(result)
            return
        status = str(result.status or "failed")
        if status in self._counts:
            self._counts[status] += 1
        if status == "failed":
            message = str(
                result.error or result.content or "bound_tool_failed"
            )[:1_000]
            self._last_error = message
            self._last_error_at_ms = self._last_activity_at_ms
            capture_agent_error(
                node="tool_dispatch.result",
                operation=result.tool_name,
                component="tool_dispatch",
                message=message,
                impact="tool_failed",
                call_id=result.call_id,
                tool_name=result.tool_name,
                extra={"details": result.details},
            )
        emit_event(
            "tool_dispatch",
            "dispatch_completed" if status == "completed" else f"dispatch_{status}",
            {
                "call_id": result.call_id,
                "tool_name": result.tool_name,
                "status": status,
                "error": result.error,
                "details": result.details,
            },
            observer=self._observer,
        )
        if self._result_sink is not None:
            await self._result_sink(result)

    @staticmethod
    def _handler_snapshot(handler: Any) -> dict[str, Any]:
        try:
            snapshot = handler.snapshot()
        except Exception as exc:
            return {"snapshot_error": str(exc) or type(exc).__name__}
        return snapshot if isinstance(snapshot, dict) else {}
