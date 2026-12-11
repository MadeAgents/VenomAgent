# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol


ResultSink = Callable[[Any], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    """Device-local tool description serialized into registration JSON."""

    name: str
    model_schema: dict[str, Any]
    timeout_ms: int = 30_000
    concurrency_key: str = ""
    result_behavior: str = "observe"
    post_action_frame_sync: bool = False
    resource_id: str = ""
    affects_resource_id: str = ""
    moves_body: bool = False
    # Device declarations opt in to per-brain visibility. Existing adapters
    # remain Task-only when they omit this field.
    scopes: frozenset[str] = frozenset({"task"})

    def __post_init__(self) -> None:
        function = self.model_schema.get("function")
        schema_name = str(function.get("name") or "") if isinstance(function, dict) else ""
        if not self.name or schema_name != self.name:
            raise ValueError("ToolSpec name must match model_schema.function.name")
        if self.timeout_ms <= 0:
            raise ValueError("ToolSpec timeout_ms must be positive")
        if self.result_behavior not in {"observe", "resample"}:
            raise ValueError(
                "ToolSpec result_behavior must be 'observe' or 'resample'"
            )
        if not isinstance(self.scopes, frozenset) or not self.scopes or not self.scopes <= {"interaction", "task"}:
            raise ValueError("ToolSpec scopes must contain interaction and/or task")


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    session_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    timestamp_ms: int = 0


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    tool_name: str
    status: str
    session_id: str = "default"
    timestamp_ms: int = 0
    content: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class ControlDispatch:
    """Immediate result of handing a tool call to an asynchronous handler."""

    status: str
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class ToolHandler(Protocol):
    def schedule(self, call: ToolCall) -> ControlDispatch:
        ...

    def set_result_sink(self, sink: ResultSink | None) -> None:
        ...

    async def close(self) -> None:
        ...

    def snapshot(self) -> dict[str, Any]:
        ...


@dataclass(frozen=True)
class ToolBinding:
    spec: ToolSpec
    handler: ToolHandler


@dataclass
class DeviceDescription:
    """Device-owned capabilities and local executors; no Agent objects."""

    perception: dict[str, str] = field(default_factory=dict)
    control: dict[str, str] = field(default_factory=dict)
    output: dict[str, str] = field(default_factory=dict)
    tool_bindings: tuple[ToolBinding, ...] = ()
    capture_ports: tuple[Any, ...] = ()
    capability_prompt: str = ""
    device_prompt: str = ""
    version: str = "1"

    def declaration(self, *, device_id: str, profile: str, device_type: str) -> dict[str, Any]:
        from dataclasses import asdict

        streams = []
        if self.capture_ports:
            streams.append({"id": "camera", "direction": "device_to_venom",
                            "kind": "video", "encoding": "jpeg"})
        return {
            "device_id": device_id, "profile": profile, "device_type": device_type,
            "version": self.version,
            "manifest": {"perception": dict(self.perception), "control": dict(self.control),
                         "output": dict(self.output)},
            "tools": [{**asdict(binding.spec), "scopes": sorted(binding.spec.scopes)}
                      for binding in self.tool_bindings],
            "manuals": ([{"id": "device.capabilities", "format": "markdown",
                          "content": self.capability_prompt}] if self.capability_prompt else []),
            "identity": {"prompt": self.device_prompt},
            "media": {"streams": streams},
        }
