# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from .contracts import ToolScope, ToolSpec


class ToolRegistry:
    """Single source of truth for tool names and per-brain visibility."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._declarations: dict[str, ToolSpec] = {}

    def register_builtin(self, spec: ToolSpec) -> None:
        if spec.provider_id != "builtin":
            raise ValueError("builtin tool must use provider_id='builtin'")
        self._register(spec)
        if not spec.implemented:
            self._declarations[spec.name] = spec

    def register_sdk(self, spec: ToolSpec) -> None:
        if spec.provider_id == "builtin":
            raise ValueError("SDK tool requires a non-builtin provider_id")
        declaration = self._declarations.get(spec.name)
        current = self._tools.get(spec.name)
        if declaration is not None and current is not None and not current.implemented:
            if (spec.schema["function"].get("parameters") != declaration.schema["function"].get("parameters")
                    or not spec.scopes or not spec.scopes <= declaration.scopes):
                raise ValueError(f"Tool implementation must preserve declared parameters and scopes: {spec.name}")
            self._tools[spec.name] = replace(declaration, handler=spec.handler,
                provider_id=spec.provider_id, timeout_sec=spec.timeout_sec, scopes=spec.scopes,
                moves_body=spec.moves_body)
        else:
            self._register(spec)

    def register_many(self, specs: Iterable[ToolSpec]) -> None:
        for spec in specs:
            if spec.provider_id == "builtin":
                self.register_builtin(spec)
            else:
                self.register_sdk(spec)

    def resolve(self, scope: ToolScope, name: str) -> ToolSpec | None:
        spec = self._tools.get(str(name or "").strip())
        return spec if spec is not None and scope in spec.scopes else None

    def schemas_for(self, scope: ToolScope) -> tuple[dict, ...]:
        return tuple(spec.schema_for(scope) for spec in self._tools.values() if scope in spec.scopes)

    def specs_for(self, scope: ToolScope) -> tuple[ToolSpec, ...]:
        return tuple(spec for spec in self._tools.values() if scope in spec.scopes)

    def all_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._tools.values())

    def catalog(self) -> tuple[dict, ...]:
        rows = []
        for spec in self._tools.values():
            scope = "interaction" if "interaction" in spec.scopes else "task"
            function = spec.schema_for(scope)["function"]
            rows.append({"kind": "tool", "name": spec.name,
                "description": str(function.get("description") or ""),
                "parameters": function.get("parameters", {}),
                "implemented": spec.implemented,
                "via_task": "task" in spec.scopes and "interaction" not in spec.scopes})
        return tuple(rows)

    def unregister_provider(self, provider_id: str) -> tuple[str, ...]:
        provider_id = str(provider_id or "").strip()
        removed = tuple(name for name, spec in self._tools.items() if spec.provider_id == provider_id)
        for name in removed:
            if name in self._declarations:
                self._tools[name] = self._declarations[name]
            else:
                self._tools.pop(name, None)
        return removed

    def _register(self, spec: ToolSpec) -> None:
        if spec.name in {"content_read", "content_write"}:
            raise ValueError("Generic content read/write tools are not exposed to brains or agents")
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec
