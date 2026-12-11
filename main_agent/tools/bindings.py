# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from main_agent.contracts import ToolBinding


class ToolBindings:
    """Handlers supplied to one session; model visibility belongs to ToolRegistry."""

    def __init__(self) -> None:
        self._bindings: dict[str, ToolBinding] = {}

    def register(self, binding: ToolBinding) -> None:
        name = binding.spec.name
        if name in self._bindings:
            raise ValueError(f"Tool already registered: {name}")
        self._bindings[name] = binding

    def register_many(self, bindings: tuple[ToolBinding, ...] | list[ToolBinding]) -> None:
        for binding in bindings:
            self.register(binding)

    def resolve(self, name: str) -> ToolBinding | None:
        return self._bindings.get(name)

    def model_tools(self) -> tuple[dict, ...]:
        return tuple(binding.spec.model_schema for binding in self._bindings.values())

    def all(self) -> tuple[ToolBinding, ...]:
        return tuple(self._bindings.values())

    def clear(self) -> None:
        self._bindings.clear()
