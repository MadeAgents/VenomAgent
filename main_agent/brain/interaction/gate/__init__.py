# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Interaction gating: the LLM semantic router plus the deterministic
input rules (stop, wake name, echo) that run in front of it."""

from .echo import EchoGuard, EchoMatch
from .llm import InputGate
from .rules import (
    STOP_CONTAINS,
    STOP_EXACT,
    STOP_GUARDS,
    WAKE_NAME_TOKENS,
    calls_robot_name,
    is_stop,
    looks_like_stop,
)

__all__ = [
    "EchoGuard",
    "EchoMatch",
    "InputGate",
    "STOP_CONTAINS",
    "STOP_EXACT",
    "STOP_GUARDS",
    "WAKE_NAME_TOKENS",
    "calls_robot_name",
    "is_stop",
    "looks_like_stop",
]
