# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Smallest complete device adapter: one tool, no hardware.

Copy this file as the starting point for your own SDK. A device adapter only has
to do three things, all through ``devices.common``:

1. ``describe()`` returns a ``DeviceDescription``: the capabilities it offers,
   the tools the agent may call (name + JSON schema), and a short prompt telling
   the agent what body it lives in.
2. Each tool has a handler. ``schedule(call)`` accepts or rejects a call at once;
   the work then runs in the background and reports a ``ToolResult`` through the
   result sink. ``cancel(call_id)`` must stop the motion it started.
3. ``connect()`` / ``shutdown()`` open and release the hardware.

``DeviceClient`` turns all of that into ``venom-device/1`` messages, so the
adapter never imports the backend or the agent. Run it with::

    python -m devices example --device-id example-01

and start the backend with ``VENOM_EMBODIMENT=example``.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from devices.common.contracts import (
    ControlDispatch,
    DeviceDescription,
    ResultSink,
    ToolBinding,
    ToolCall,
    ToolResult,
    ToolSpec,
)

EXAMPLE_SET_LIGHT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "example_set_light",
        "description": "打开或关闭示例设备的指示灯；打开时可以指定颜色。",
        "parameters": {
            "type": "object",
            "properties": {
                "on": {"type": "boolean", "description": "true 打开，false 关闭。"},
                "color": {
                    "type": "string",
                    "enum": ["white", "red", "green", "blue"],
                    "description": "打开时的颜色，省略为 white。",
                },
            },
            "required": ["on"],
            "additionalProperties": False,
        },
    },
}

EXAMPLE_SET_LIGHT_SPEC = ToolSpec(
    name="example_set_light",
    model_schema=EXAMPLE_SET_LIGHT_TOOL,
    timeout_ms=5_000,
    concurrency_key="example_light",
    # Let the interaction brain call it directly, as well as the task brain.
    scopes=frozenset({"interaction", "task"}),
)

EXAMPLE_DEVICE_PROMPT = "你连接着一台示例设备，它只有一盏可以开关并变色的指示灯。"


class ExampleLightHandler:
    """Executes ``example_set_light``. Replace the body of ``_run`` with real SDK calls."""

    def __init__(self) -> None:
        self._sink: ResultSink | None = None
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.light = {"on": False, "color": "white"}

    def set_result_sink(self, sink: ResultSink | None) -> None:
        self._sink = sink

    def schedule(self, call: ToolCall) -> ControlDispatch:
        if not isinstance(call.arguments.get("on"), bool):
            return ControlDispatch(status="rejected", reason="on must be true or false")
        task = asyncio.get_running_loop().create_task(self._run(call), name=f"example-light-{call.call_id}")
        self._tasks[call.call_id] = task
        task.add_done_callback(lambda _done, key=call.call_id: self._tasks.pop(key, None))
        return ControlDispatch(status="accepted")

    async def _run(self, call: ToolCall) -> None:
        await asyncio.sleep(0.05)  # stands in for the time the hardware needs
        self.light = {"on": call.arguments["on"], "color": str(call.arguments.get("color") or "white")}
        text = f"指示灯已打开，颜色 {self.light['color']}。" if self.light["on"] else "指示灯已关闭。"
        await self._report(ToolResult(
            call_id=call.call_id, tool_name=call.name, status="completed", session_id=call.session_id,
            timestamp_ms=int(time.time() * 1000), content=text, details={"light": dict(self.light)},
        ))

    async def _report(self, result: ToolResult) -> None:
        if self._sink is not None:
            await self._sink(result)

    async def cancel(self, call_id: str) -> None:
        task = self._tasks.get(call_id)
        if task is not None:
            task.cancel()

    async def close(self) -> None:
        for task in tuple(self._tasks.values()):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks.values()), return_exceptions=True)

    def snapshot(self) -> dict[str, Any]:
        return {"light": dict(self.light), "active_calls": len(self._tasks)}


class ExampleAdapter:
    """Device-side description and lifecycle; no backend or agent imports."""

    def __init__(self, **_options: Any) -> None:
        self.control = ExampleLightHandler()

    def describe(self) -> DeviceDescription:
        return DeviceDescription(
            control={"control.example.light": "example_set_light"},
            tool_bindings=(ToolBinding(spec=EXAMPLE_SET_LIGHT_SPEC, handler=self.control),),
            device_prompt=EXAMPLE_DEVICE_PROMPT,
        )

    def describe_state(self) -> str:
        light = self.control.light
        return f"指示灯：{'开，' + light['color'] if light['on'] else '关'}"

    async def connect(self) -> None:
        """Open the hardware connection here."""

    async def shutdown(self) -> None:
        await self.control.close()
