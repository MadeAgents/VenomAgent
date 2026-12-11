# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from main_agent.perception.asr.contracts import AsrSignal

from .contracts import GateDecision
from .intent_gate import AsrIntentGate
from .priority_gate import PriorityGate
from .quality_gate import AsrQualityGate


class PerceptionGatePipeline:
    def __init__(
        self,
        *,
        quality_enabled: bool = True,
        min_voiced_ms: int = 160,
        priority_window_margin_ms: int = 250,
        user_speech_type: Literal["unprotected", "protected"] = "protected",
    ) -> None:
        self.intent = AsrIntentGate()
        self.quality = AsrQualityGate(
            enabled=quality_enabled,
            min_voiced_ms=min_voiced_ms,
        )
        self.priority = PriorityGate(
            window_margin_ms=priority_window_margin_ms,
            user_speech_type=user_speech_type,
        )

    def begin_priority_speech(
        self,
        *,
        session_id: str,
        capture_id: str,
        timestamp_ms: int,
    ) -> GateDecision:
        return self.priority.begin_priority_speech(
            session_id=session_id,
            capture_id=capture_id,
            timestamp_ms=timestamp_ms,
        )

    def end_priority_speech(
        self,
        *,
        session_id: str,
        capture_id: str,
        timestamp_ms: int,
    ) -> GateDecision:
        return self.priority.end_priority_speech(
            session_id=session_id,
            capture_id=capture_id,
            timestamp_ms=timestamp_ms,
        )

    def process_asr(self, signal: AsrSignal) -> AsrSignal:
        intent = self.intent.inspect(signal.text)
        checked = self.quality.apply(signal, intent=intent)
        decision = self.priority.classify_asr(
            session_id=signal.session_id,
            event_kind=signal.kind,
            timestamp_ms=signal.timestamp_ms,
            start_timestamp_ms=signal.start_timestamp_ms,
            intent=intent,
            decision_eligible=not bool(checked.metadata.get("suppress_decision")),
        )
        annotated = replace(
            checked,
            metadata={**dict(checked.metadata), **decision.as_metadata()},
        )
        consumed = self.priority.accept_asr(annotated)
        if not consumed:
            return annotated
        return replace(
            annotated,
            metadata={**dict(annotated.metadata), "priority_speech_consumed": True},
        )

    def classify_event(
        self,
        *,
        source_role: str,
        event_kind: str,
        timestamp_ms: int,
        decision_eligible: bool = True,
    ) -> GateDecision:
        return self.priority.classify(
            source_role=source_role,
            event_kind=event_kind,
            timestamp_ms=timestamp_ms,
            decision_eligible=decision_eligible,
        )
