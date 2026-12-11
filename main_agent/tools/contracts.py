# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any, Literal
from uuid import uuid4


ToolScope = str  # Capability label; no separate brain identity or registration system.
ToolStatus = Literal["completed", "failed", "cancelled"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, name: str, arguments: dict[str, Any] | None = None) -> "ToolCall":
        return cls(
            id=f"call_{uuid4().hex[:12]}",
            name=str(name or "").strip(),
            arguments=dict(arguments or {}),
        )


@dataclass(frozen=True)
class ToolResult:
    id: str
    status: ToolStatus
    content: Any = ""


@dataclass(frozen=True)
class InvocationContext:
    scope: ToolScope
    task_id: str = ""
    session_id: str = "default"
    turn_id: str = ""
    # Verbatim triggering input and its source time, used when a tool creates
    # durable work that must remain attached to the originating session.
    input_text: str = ""
    source_timestamp_ms: int = 0
    source_frame_refs: tuple[str, ...] = ()
    candidate_refs: tuple[str, ...] = ()
    candidate_expires_ms: int = 0
    # Transient turns execute normally but must not leak their tool
    # results into later model context or the durable runtime timeline.
    record_history: bool = True
    source_input_id: str = ""
    source_snapshot_ref: str = ""
    decision_context_ref: str = ""
    source_snapshots: tuple[Any, ...] = ()
    # Current person presence is required by the task-delivery identity guard.
    decision_context: dict[str, Any] = field(default_factory=dict)


ToolHandler = Callable[[ToolCall, InvocationContext], Awaitable[Any] | Any]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    schema: dict[str, Any]
    handler: ToolHandler | None
    scopes: frozenset[ToolScope]
    timeout_sec: float = 30.0
    provider_id: str = "builtin"
    scope_schemas: dict[str, dict[str, Any]] = field(default_factory=dict)
    moves_body: bool = False
    effect: Literal["internal", "external", "read"] = "internal"

    @property
    def implemented(self) -> bool:
        return self.handler is not None

    def schema_for(self, scope: ToolScope) -> dict[str, Any]:
        schema = deepcopy(self.scope_schemas.get(scope, self.schema))
        if not self.implemented:
            function = schema["function"]
            function["description"] = (
                "[未实现] 当前环境没有该能力，请勿调用；以下保留动作含义与参数契约。\n"
                + str(function.get("description") or ""))
        return schema

    def __post_init__(self) -> None:
        function = self.schema.get("function") if isinstance(self.schema, dict) else None
        schema_name = str(function.get("name") or "") if isinstance(function, dict) else ""
        if not self.name or self.name != schema_name:
            raise ValueError("ToolSpec name must match schema.function.name")
        if not self.scopes:
            raise ValueError("ToolSpec requires at least one scope")
        if self.handler is not None and not callable(self.handler):
            raise TypeError("ToolSpec handler must be callable or None")
        if self.timeout_sec <= 0:
            raise ValueError("ToolSpec timeout_sec must be positive")
