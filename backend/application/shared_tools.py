# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Keep device-wide arbitration while routing results to their conversation."""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import replace
from uuid import uuid4

from main_agent.contracts import ControlDispatch, ToolBinding


class SharedToolPool:
    def __init__(self, bindings) -> None:
        self.original = tuple(bindings)
        self.owners = {}
        self.handlers = {id(b.handler): b.handler for b in self.original}
        for handler in self.handlers.values():
            handler.set_result_sink(self._result)

    def bindings(self):
        proxies = {key: _SessionToolHandler(self, handler) for key, handler in self.handlers.items()}
        return tuple(ToolBinding(spec=b.spec, handler=proxies[id(b.handler)]) for b in self.original)

    async def _result(self, result) -> None:
        owned = self.owners.pop(result.call_id, None)
        if owned is None:
            return
        proxy, original, session_id = owned
        proxy.calls.pop(original, None)
        if proxy.sink is not None:
            await proxy.sink(replace(result, call_id=original, session_id=session_id))

    async def close(self) -> None:
        await asyncio.gather(*(h.close() for h in self.handlers.values()), return_exceptions=True)
        self.owners.clear()


class _SessionToolHandler:
    def __init__(self, pool, handler) -> None:
        self.pool, self.handler = pool, handler
        self.sink = None
        self.calls = {}
        self.recent_calls = OrderedDict()
        self._recoveries = set()
        self.closed = False

    def set_result_sink(self, sink) -> None:
        self.sink = sink

    def schedule(self, call):
        if self.closed:
            return ControlDispatch(status="failed", reason="session_closed")
        wire_id = "session-tool-" + uuid4().hex
        self.calls[call.call_id] = wire_id
        self.pool.owners[wire_id] = (self, call.call_id, call.session_id)
        try:
            result = self.handler.schedule(replace(call, call_id=wire_id))
        except BaseException:
            self.pool.owners.pop(wire_id, None)
            self.calls.pop(call.call_id, None)
            raise
        if result.status != "accepted":
            self.pool.owners.pop(wire_id, None)
            self.calls.pop(call.call_id, None)
        else:
            self.recent_calls[call.call_id] = (wire_id, call.session_id)
            while len(self.recent_calls) > 256:
                self.recent_calls.popitem(last=False)
        return result

    async def wait_for_recovery(self, outcome):
        recover = getattr(self.handler, "wait_for_recovery", None)
        owned = self.recent_calls.get(outcome.call_id)
        if self.closed or owned is None or owned[1] != outcome.session_id or not callable(recover):
            return False
        wire_id = owned[0]
        task = asyncio.create_task(recover(replace(outcome, call_id=wire_id)))
        self._recoveries.add(task)
        try:
            return bool(await task)
        finally:
            self._recoveries.discard(task)

    def cancel(self, call_id, reason=""):
        cancel = getattr(self.handler, "cancel", None)
        wire_id = self.calls.get(call_id)
        return bool(wire_id and callable(cancel) and cancel(wire_id, reason))

    async def close(self) -> None:
        self.closed = True
        self.sink = None
        for original, wire_id in list(self.calls.items()):
            self.cancel(original, "session_closed")
            self.pool.owners.pop(wire_id, None)
        self.calls.clear()
        self.recent_calls.clear()
        for task in tuple(self._recoveries):
            task.cancel()
        if self._recoveries:
            await asyncio.gather(*self._recoveries, return_exceptions=True)

    def snapshot(self):
        return self.handler.snapshot()
