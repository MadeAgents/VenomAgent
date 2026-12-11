# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Build the P1 frozen capability catalog from bound roles and additive tools."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

from main_agent.contracts import ToolBinding, ToolSpec
from .agent_bindings import AgentBindings
from .channel_handler import ChannelToolHandler
from .device_capabilities import media_capabilities

DEGRADED_CAPABILITY_PROMPT = "（设备 adapter 离线：当前没有动态注册的设备工具或能力手册。）"


def catalog_plan(registry, table):
    declarations = registry.catalog_declarations()
    by_name = {}
    for declaration in declarations:
        for spec in declaration.tools:
            by_name.setdefault(spec.name, []).append((declaration, spec))
    # Reserve every original name before allocating qualified handles. A raw
    # name such as b.look must not collide with another device's alias.
    reserved = set(by_name)
    plan = []
    for name, owners in sorted(by_name.items()):
        routing_spec = next((spec for _, spec in owners if spec.moves_body), owners[0][1])
        preferred = table.preferred_devices(routing_spec)
        def order(owner):
            declaration, spec = owner
            return (preferred.index(declaration.device_id) if declaration.device_id in preferred else len(preferred),
                    registry._devices[declaration.device_id].connected_at_ms, declaration.device_id)
        for index, (declaration, spec) in enumerate(sorted(owners, key=order)):
            handle = name
            if index:
                base = f"{declaration.device_id}.{name}"
                handle = base
                suffix = 2
                while handle in reserved:
                    handle = f"{base}.{suffix}"
                    suffix += 1
                reserved.add(handle)
            plan.append((declaration, spec, handle))
    return plan


def _ordered_declarations(registry, table):
    preferred = table.preferred_devices()
    # Tool targets participate additively even without media roles. A device
    # with only manuals/context participates once it owns a session role.
    relevant = [d for d in registry.catalog_declarations() if d.tools or d.device_id in preferred]
    return sorted(relevant, key=lambda d: (
        preferred.index(d.device_id) if d.device_id in preferred else len(preferred), d.device_id))


def catalog_digest(registry, table) -> str:
    plan = catalog_plan(registry, table)
    declarations = _ordered_declarations(registry, table)
    value = {"tools": [(d.device_id, spec.__dict__, handle) for d, spec, handle in plan],
             "manuals": [(d.device_id, d.capability_prompt) for d in declarations if d.capability_prompt],
             "device_prompt": next((d.device_prompt for d in declarations if d.device_prompt), ""),
             "control": [(d.device_id, d.control_map) for d in declarations if d.control_map]}
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=lambda value: sorted(value)).encode()).hexdigest()


def apply_device_catalog(bindings: AgentBindings, registry: Any, *, identity: str,
                         selector: str = "", session_provider=None, binding_table=None) -> AgentBindings:
    if binding_table is None:
        from .binding import device_bindings
        binding_table = device_bindings
    declarations = _ordered_declarations(registry, binding_table)
    capabilities = media_capabilities(identity)
    for declaration in reversed(declarations):
        capabilities.update(declaration.control_map)
    tools = []
    def execution_state(device_id):
        for port in bindings.capture_ports:
            lookup = getattr(port, "execution_state_for", None)
            if callable(lookup):
                state = lookup(device_id)
                if state is not None:
                    return state
        for port in bindings.capture_ports:
            if getattr(port, "source_id", None) == device_id:
                lookup = getattr(port, "latest_execution_state", None)
                if callable(lookup):
                    return lookup()
        return None

    for declaration, spec, handle in catalog_plan(registry, binding_table):
        schema = dict(spec.model_schema)
        schema["function"] = {**schema.get("function", {}), "name": handle}
        tools.append(ToolBinding(
            spec=replace(spec, name=handle, model_schema=schema),
            handler=ChannelToolHandler(
                spec=spec, wire_name=spec.name,
                session_provider=session_provider or (lambda device_id=declaration.device_id: registry.control_session(device_id)),
                revision_provider=lambda sid, table=binding_table: table.for_session(sid).revision,
                execution_state_provider=execution_state)))
    return replace(bindings, tool_bindings=tuple(tools), capabilities=capabilities,
                   capability_prompt="\n\n".join(d.capability_prompt.strip() for d in declarations
                                                  if d.capability_prompt.strip()) or DEGRADED_CAPABILITY_PROMPT,
                   device_prompt=next((d.device_prompt for d in declarations if d.device_prompt), bindings.device_prompt))
