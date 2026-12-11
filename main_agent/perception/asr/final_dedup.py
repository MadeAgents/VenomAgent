# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from collections import OrderedDict, deque
from typing import Any, Callable

from main_agent.perception.asr.contracts import AsrSignal
from main_agent.perception.config import AsrFinalDedupConfig

# Replay evidence lives far longer than the duplicate window; utterance ids
# are tiny, so a generous flat cap keeps memory bounded without config.
_UTTERANCE_LIMIT = 512
_UTTERANCE_TTL_MS = 10 * 60 * 1000


class AsrFinalDedup:
    """Drop replayed or stale speech finals before they reach the gate.

    A stalled provider connection can re-deliver already-published finals in
    one burst — observed in the field as 13 finals flushed together, 9 of
    them the same utterance id and the rest re-segmented copies differing
    only in punctuation. Three guards, cheapest first:

    1. stale: the final arrived long after its speech ended, so acting on it
       can only delay newer commands;
    2. utterance id: the exact same ``session:start_ts`` was delivered;
    3. normalized text: the same session said the same thing (ignoring
       whitespace/punctuation) within the duplicate window.

    Only delivered finals are remembered. The caller reports drops through
    its own observability using the returned record.
    """

    def __init__(
        self,
        config: AsrFinalDedupConfig | None = None,
        *,
        now_ms: Callable[[], int] | None = None,
    ) -> None:
        self._config = config or AsrFinalDedupConfig()
        self._now_ms = now_ms or (lambda: int(time.time() * 1000))
        self._utterances: OrderedDict[str, int] = OrderedDict()
        self._texts: dict[str, deque[tuple[str, int]]] = {}

    def is_replay(self, signal: AsrSignal, *, remember: bool = True) -> dict[str, Any] | None:
        """Return a drop record when this final is a replay or stale, else
        ``None`` (and remember the final as delivered)."""

        config = self._config
        # ``signal.timestamp_ms`` is the utterance end timestamp on the live
        # ASR path, not the time the provider returned the final.  Prefer the
        # provider-final wall clock so stale finals can actually age.  Direct
        # and synthetic callers do not carry it, so retain their source clock.
        now_ms = int(
            signal.metadata.get("provider_final_timestamp_ms")
            or signal.timestamp_ms
            or self._now_ms()
        )
        start_ms = int(signal.start_timestamp_ms or signal.timestamp_ms or 0)
        end_ms = int(signal.end_timestamp_ms or start_ms)
        utterance_id = self._utterance_id(signal)
        base = {
            "utterance_id": utterance_id,
            "transcript": str(signal.text or ""),
            "age_ms": max(0, int(signal.metadata.get("result_age_ms", now_ms - end_ms))),
        }

        if config.stale_final_ms and base["age_ms"] > config.stale_final_ms:
            return {**base, "reason": "stale_final"}
        if not config.enabled:
            return None

        self._forget_expired(now_ms)
        if utterance_id in self._utterances:
            return {**base, "reason": "utterance_id"}

        normalized = _normalize_final_text(signal.text)
        window = self._texts.setdefault(
            signal.session_id or "default",
            deque(maxlen=max(1, config.capacity)),
        )
        if config.duplicate_window_ms:
            fresh = deque(
                entry
                for entry in window
                if now_ms - entry[1] <= config.duplicate_window_ms
            )
            window.clear()
            window.extend(fresh)
        if normalized and any(entry[0] == normalized for entry in window):
            return {**base, "reason": "text_replay"}

        if remember:
            self.remember(signal)
        return None

    @staticmethod
    def _utterance_id(signal: AsrSignal) -> str:
        return str(signal.metadata.get("utterance_id") or (
            f"{signal.session_id or 'default'}:{int(signal.start_timestamp_ms or signal.timestamp_ms or 0)}"
        ))

    def remember(self, signal: AsrSignal) -> None:
        if not self._config.enabled:
            return
        now_ms = int(signal.metadata.get("provider_final_timestamp_ms") or signal.timestamp_ms or self._now_ms())
        self._forget_expired(now_ms)
        self._utterances[self._utterance_id(signal)] = now_ms
        while len(self._utterances) > _UTTERANCE_LIMIT:
            self._utterances.popitem(last=False)
        normalized = _normalize_final_text(signal.text)
        window = self._texts.setdefault(signal.session_id or "default", deque(maxlen=self._config.capacity))
        if normalized:
            window.append((normalized, now_ms))

    def _forget_expired(self, now_ms: int) -> None:
        expired = [
            key
            for key, ts in self._utterances.items()
            if now_ms - ts > _UTTERANCE_TTL_MS
        ]
        for key in expired:
            del self._utterances[key]


def _normalize_final_text(text: str) -> str:
    """Punctuation/whitespace-insensitive key: provider replays re-segment
    utterances, so ``我确实，哎，算了，快。`` and ``我确实哎算了快`` must match."""

    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())
