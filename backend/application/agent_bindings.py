# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Backend-owned wiring into the Agent's public interfaces."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from main_agent.contracts import CapturePort, OutputPort, ToolBinding


@dataclass
class AgentBindings:
    identity: str
    capture_ports: tuple[CapturePort, ...]
    tool_bindings: tuple[ToolBinding, ...] = ()
    output_port: OutputPort | None = None
    input_bridge: Any | None = None
    capability_prompt: str = ""
    device_prompt: str = ""
    capabilities: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = [binding.spec.name for binding in self.tool_bindings]
        if len(names) != len(set(names)):
            raise ValueError("Agent tool binding names must be unique")

    def snapshot(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "capabilities": {key: {"provider": value, "mode": "native"}
                             for key, value in self.capabilities.items()},
            "tools": [binding.spec.name for binding in self.tool_bindings],
            "output": self.output_port.snapshot() if self.output_port is not None else None,
        }
