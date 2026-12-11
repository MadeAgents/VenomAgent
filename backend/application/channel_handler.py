# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Generic ToolHandler that executes declared tools over the SDK channel.

This is the only handler venom needs for channel-declared device tools.
It does no device-specific validation: the declaration is authoritative,
and whether a call succeeds is the adapter's and the device runtime's
responsibility.  venom dispatches the call, enforces the declared
concurrency policy, and reports the result.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Any, Callable

from main_agent.contracts import ControlDispatch, ResultSink, ToolCall, ToolResult, ToolSpec
from utils.observer import NoOpTraceObserver

from .device_registry import DeviceChannelError, DeviceChannelSession
from .stop_recovery import wait_for_stop_recovery

# Small grace on top of the declared timeout so the adapter's own bounded
# wait can complete and answer before venom gives up.
_TIMEOUT_GRACE_SEC = 5.0


class ChannelToolHandler:
    """Bridges one declared ToolSpec to ``sdk_call`` over the channel."""

    def __init__(
        self,
        *,
        spec: ToolSpec,
        session_provider: Callable[[], DeviceChannelSession | None],
        observer: Any | None = None,
        wire_name: str | None = None,
        revision_provider: Callable[[str], int] | None = None,
        execution_state_provider: Callable[[str], dict[str, Any] | None] | None = None,
    ) -> None:
        self._spec = spec
        self._session_provider = session_provider
        # Catalog handles may be qualified (``device.tool``) on name
        # collisions; the device only knows its original declared name.
        self._wire_name = wire_name or spec.name
        self._revision_provider = revision_provider or (lambda _: 0)
        self._execution_state_provider = execution_state_provider or (lambda _: None)
        self._recent_results: OrderedDict[str, ToolResult] = OrderedDict()
        self._call_targets: dict[str, DeviceChannelSession] = {}
        self._observer = observer or NoOpTraceObserver()
        self._result_sink: ResultSink | None = None
        self._busy_key = str(spec.concurrency_key or "")
        self._closed = False
        self._tasks: set[asyncio.Task[None]] = set()
        self._by_call: dict[str, asyncio.Task[None]] = {}
        self._cancels: set[asyncio.Task[None]] = set()

    # -- ToolHandler protocol ------------------------------------------------
    def schedule(self, call: ToolCall) -> ControlDispatch:
        if self._closed:
            return ControlDispatch(status="failed", reason="sdk_channel_closed")
        session = self._session()
        if session is None:
            return ControlDispatch(status="failed", reason="sdk_channel_disconnected")
        if self._busy_key and self._busy_key in session.busy_keys:
            return ControlDispatch(
                status="failed",
                reason="sdk_busy",
                details={"concurrency_key": self._busy_key},
            )
        if self._busy_key:
            session.busy_keys.add(self._busy_key)
        task = asyncio.create_task(
            self._execute(call, session, self._revision_provider(call.session_id)),
            name=f"sdk-tool-{call.name}-{call.call_id}"
        )
        self._call_targets[call.call_id] = session
        self._tasks.add(task)
        self._by_call[call.call_id] = task
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(lambda _done, key=call.call_id: self._by_call.pop(key, None))
        task.add_done_callback(lambda _done, key=call.call_id: self._call_targets.pop(key, None))
        return ControlDispatch(status="accepted", details=self._identity(session))

    def cancel(self, call_id: str, reason: str = "") -> bool:
        """Abort an in-flight dispatched call on the device.

        The executor task itself is left alone: like the timeout path, the
        abort is delivered through ``session.cancel`` and the pending call
        settles with a result the sink reports normally.
        """

        task = self._by_call.get(str(call_id or "").strip())
        if task is None or task.done():
            return False
        session = self._call_targets.get(call_id)
        if session is None:
            return False
        try:
            abort = asyncio.create_task(
                session.cancel(str(call_id), str(reason or "cancelled")),
                name=f"sdk-tool-cancel-{call_id}",
            )
        except Exception:
            return False
        self._cancels.add(abort)
        abort.add_done_callback(self._cancels.discard)
        abort.add_done_callback(_retrieve_cancel_exception)
        return True

    def set_result_sink(self, sink: ResultSink | None) -> None:
        self._result_sink = sink

    async def wait_for_recovery(self, outcome: ToolResult) -> bool:
        if self._closed or (outcome.call_id not in self._call_targets and outcome.call_id not in self._recent_results):
            return False
        return await wait_for_stop_recovery(outcome,
            result_provider=self._recent_results.get,
            tool_state_provider=lambda _: self.snapshot(),
            state_provider=self._execution_state_provider,
            device_tool_name=self._wire_name)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Every cancellation goes to the socket captured at dispatch, even
        # after the registry has replaced or detached its current channel.
        for call_id, target in tuple(self._call_targets.items()):
            try:
                await target.cancel(call_id, "handler_closed")
            except Exception:
                pass
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        session = self._session()
        if session is not None and self._busy_key:
            session.busy_keys.discard(self._busy_key)
        self._recent_results.clear()

    def snapshot(self) -> dict[str, Any]:
        session = self._session()
        busy = bool(
            self._busy_key and session is not None and self._busy_key in session.busy_keys
        )
        return {"enabled": not self._closed and session is not None, "busy": busy, **self._identity(session)}

    @staticmethod
    def _identity(session: DeviceChannelSession | None) -> dict[str, str]:
        return {"device_id": getattr(session, "sdk_id", ""),
                "device_connection_id": getattr(session, "connection_id", "")}

    # -- internals -----------------------------------------------------------
    def _session(self) -> DeviceChannelSession | None:
        try:
            return self._session_provider()
        except Exception:
            return None

    async def _execute(self, call: ToolCall, session: DeviceChannelSession, revision: int = 0) -> None:
        status = "failed"
        error = ""
        details: dict[str, Any] = {"tool": call.name, "binding_revision": revision,
                                  "device_tool": self._wire_name, **self._identity(session)}
        self._emit("sdk_tool_started", {"tool": call.name, "tool_call_id": call.call_id})
        try:
            timeout_sec = self._spec.timeout_ms / 1000.0 + _TIMEOUT_GRACE_SEC
            try:
                contextual_call = getattr(session, "call_with_session", None)
                result = await (contextual_call or session.call)(
                    **({"session_id": call.session_id} if contextual_call else {}),
                    call_id=call.call_id,
                    tool=self._wire_name,
                    arguments=dict(call.arguments),
                    timeout_sec=timeout_sec,
                )
            except asyncio.TimeoutError:
                await session.cancel(call.call_id, "timeout")
                raise DeviceChannelError(
                    f"sdk_call timeout after {timeout_sec:.0f}s ({call.name})"
                ) from None
            payload = result.get("result") if isinstance(result.get("result"), dict) else {}
            details.update(payload)
            # These fields come from the transport, never from tool payloads.
            details.update(self._identity(session))
            details["binding_revision"] = revision
            details["device_confirmed"] = result.get("device_confirmed") is True
            if result.get("ok"):
                status = "completed"
            elif payload.get("status") == "cancelled" or result.get("error") == "cancelled":
                status = "cancelled"
                error = str(result.get("error") or "cancelled")
            else:
                error = str(result.get("error") or "sdk tool failed")
            self._emit(
                "sdk_tool_finished" if status == "completed" else "sdk_tool_error",
                {**details, "error": error},
            )
        except asyncio.CancelledError:
            status = "cancelled"
            error = "cancelled"
            raise
        except DeviceChannelError as exc:
            error = str(exc)
            self._emit("sdk_tool_error", {"tool": call.name, "error": error})
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._emit("sdk_tool_error", {"tool": call.name, "error": error})
        finally:
            if session is not None and self._busy_key:
                session.busy_keys.discard(self._busy_key)
            receipt = ToolResult(
                    call_id=call.call_id,
                    tool_name=call.name,
                    status=status,
                    session_id=call.session_id,
                    timestamp_ms=int(time.time() * 1000),
                    details=details,
                    error=error,
                )
            self._recent_results[call.call_id] = receipt
            while len(self._recent_results) > 256:
                self._recent_results.popitem(last=False)
            if self._result_sink is not None:
                await self._result_sink(receipt)

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            self._observer.emit("sdk_channel", event_type, payload)
        except Exception:
            pass


def _retrieve_cancel_exception(task: asyncio.Task[None]) -> None:
    if task.cancelled():
        return
    try:
        task.exception()
    except (asyncio.CancelledError, Exception):
        pass
