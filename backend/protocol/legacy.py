# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Translate deployed legacy peer metadata at the transport boundary."""
from config.connection_defaults import legacy_peer_capabilities

_LEGACY_BODY_TOOLS = frozenset({"robot_execute", "wonderbot_motion"})


def tool_moves_body(payload: dict) -> bool:
    return bool(payload.get("moves_body", payload.get("name") in _LEGACY_BODY_TOOLS))
