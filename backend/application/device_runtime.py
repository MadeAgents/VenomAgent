# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Build backend I/O and tools for the Agent from protocol declarations."""
from __future__ import annotations

from config import embodiment_id, runtime_session_id
from config.connection_defaults import resource_family

from .agent_bindings import AgentBindings
from .device_binding import apply_device_catalog
from .device_capabilities import media_capabilities
from .device_io import DeviceCapturePort, DeviceOutputPort
from .device_registry import device_registry
from .binding import device_bindings


def resolve_agent_bindings(identity=None, *, session_id=None, observer=None):
    identity = identity or embodiment_id()
    capabilities = media_capabilities(identity)
    capture = DeviceCapturePort(
        session_id=session_id or runtime_session_id(identity),
        source_kind=resource_family(capabilities.get("perception.image", "device")))
    bindings = AgentBindings(
        identity=identity, capture_ports=(capture,), input_bridge=capture,
        output_port=DeviceOutputPort(observer=observer), capabilities=capabilities)
    return apply_device_catalog(bindings, device_registry,
        identity=identity, binding_table=device_bindings)
