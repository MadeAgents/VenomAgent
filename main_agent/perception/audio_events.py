# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Rule-based audio intent detection, independent of output policy."""
from __future__ import annotations

from collections import OrderedDict

from .asr.contracts import AsrSignal


class AudioIntentDetector:
    def __init__(self, min_chars: int = 3) -> None:
        self._min_chars = min_chars
        self._starts: dict[str, int] = {}
        self._emitted: OrderedDict[tuple, None] = OrderedDict()

    def observe(self, signal: AsrSignal) -> dict | None:
        start = int(signal.start_timestamp_ms or self._starts.get(signal.session_id) or signal.timestamp_ms)
        if signal.kind == "speech_start":
            self._starts[signal.session_id] = start
        if signal.kind in {"speech_final", "speech_aborted"}:
            self._starts.pop(signal.session_id, None)
        if signal.kind not in {"speech_partial", "speech_final"}:
            return None
        count = sum(char.isalnum() for char in signal.text)
        key = signal.session_id, signal.metadata.get("asr_generation"), start
        if count < self._min_chars or key in self._emitted:
            return None
        self._emitted[key] = None
        while len(self._emitted) > 128:
            self._emitted.popitem(last=False)
        return {"name": "audio.barge_in", "reason": "asr_min_chars", "char_count": count,
                "utterance_id": f"{key[1]}:{start}", "start_timestamp_ms": start,
                "asr_generation": key[1], "source_kind": signal.kind}
