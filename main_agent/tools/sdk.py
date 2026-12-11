# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .contracts import ToolScope, ToolSpec
from .registry import ToolRegistry


class SDKToolManager:
    """Register SDK capabilities in the same registry as built-ins."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def register_sdk_tools(self, provider: Any) -> tuple[str, ...]:
        provider_id = str(getattr(provider, "provider_id", "") or "").strip()
        if not provider_id or provider_id == "builtin":
            raise ValueError("SDK provider requires a unique provider_id")
        source = getattr(provider, "tool_specs", None)
        specs = source() if callable(source) else source
        if specs is None:
            raise TypeError("SDK provider must expose tool_specs")
        registered: list[str] = []
        try:
            for raw in specs:
                if not isinstance(raw, ToolSpec):
                    raise TypeError("SDK tool_specs must contain ToolSpec values")
                scopes: frozenset[ToolScope] = raw.scopes or frozenset({"task"})
                spec = replace(raw, provider_id=provider_id, scopes=scopes)
                self.registry.register_sdk(spec)
                registered.append(spec.name)
        except Exception:
            self.registry.unregister_provider(provider_id)
            raise
        return tuple(registered)

    def unregister_sdk_tools(self, provider_id: str) -> tuple[str, ...]:
        return self.registry.unregister_provider(provider_id)


def register_sdk_tools(registry: ToolRegistry, provider: Any) -> tuple[str, ...]:
    return SDKToolManager(registry).register_sdk_tools(provider)


def unregister_sdk_tools(registry: ToolRegistry, provider_id: str) -> tuple[str, ...]:
    return SDKToolManager(registry).unregister_sdk_tools(provider_id)
