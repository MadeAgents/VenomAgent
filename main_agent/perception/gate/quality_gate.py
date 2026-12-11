# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
from dataclasses import replace

from main_agent.perception.asr.contracts import AsrSignal

from .contracts import IntentDecision


_MEANINGFUL_TEXT = re.compile(r"[\w\u3400-\u9fff]", re.UNICODE)


class AsrQualityGate:
    """Per-final ASR quality checks; deliberately does not batch fragments."""

    def __init__(self, *, enabled: bool = True, min_voiced_ms: int = 160) -> None:
        self._enabled = bool(enabled)
        self._min_voiced_ms = max(0, int(min_voiced_ms))

    def apply(self, signal: AsrSignal, *, intent: IntentDecision) -> AsrSignal:
        if signal.kind != "speech_final":
            return signal

        metadata = dict(signal.metadata)
        accepted, reason = self._evaluate(signal, intent=intent)
        metadata.update({
            "quality_accepted": accepted,
            "quality_reason": reason,
        })
        if not accepted:
            metadata["suppress_decision"] = True
        return replace(signal, metadata=metadata)

    def _evaluate(
        self,
        signal: AsrSignal,
        *,
        intent: IntentDecision,
    ) -> tuple[bool, str]:
        if not self._enabled:
            return True, "quality_gate_disabled"
        text = str(signal.text or "").strip()
        if not text:
            return False, "empty_transcript"
        if intent.is_stop:
            return True, "stop_intent"
        if not _MEANINGFUL_TEXT.search(text):
            return False, "punctuation_only"
        voiced_ms = int(signal.metadata.get("voiced_ms") or 0)
        compact = "".join(text.split())
        if voiced_ms and voiced_ms < self._min_voiced_ms and len(compact) <= 1:
            return False, "too_short"
        return True, "accepted"
