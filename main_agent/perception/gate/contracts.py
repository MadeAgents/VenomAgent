# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


SchedulingType = Literal["unprotected", "protected", "priority_speech"]


def scheduling_rank(value: str) -> int:
    return {
        "unprotected": 1,
        "protected": 2,
        "priority_speech": 3,
    }.get(str(value or ""), 1)


@dataclass(frozen=True)
class IntentDecision:
    name: str = ""
    matched_rule: str = ""

    @property
    def is_stop(self) -> bool:
        return self.name == "stop"


@dataclass(frozen=True)
class GateDecision:
    source_role: str
    scheduling_type: SchedulingType
    decision_eligible: bool = True
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, Any]:
        return {
            "gate_version": 1,
            "source_role": self.source_role,
            "scheduling_type": self.scheduling_type,
            "decision_eligible": self.decision_eligible,
            "gate_reason": self.reason,
            **dict(self.metadata),
        }
