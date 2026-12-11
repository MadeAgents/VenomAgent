# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

DEFERRED_LIMIT = 8


@dataclass(frozen=True)
class DeferredInput:
    """A user input parked until the next recall review clears the board."""

    input_id: str
    text: str
    reason: str  # superseded (displaced by a newer input) | gated (held by the gate)
    ts: int
    source: Any = None


class DeferredBoard:
    """Runtime-owned parking lot for user inputs awaiting recall review.

    Pure state: no wakes, no listeners. The only consumer is the interaction
    brain's recall_review turn, which judges and clears the whole board.
    """

    def __init__(self, *, limit: int = DEFERRED_LIMIT) -> None:
        self._items: list[DeferredInput] = []
        self._limit = max(1, limit)

    def add(self, input_id: str, text: str, reason: str, *, source: Any = None) -> DeferredInput | None:
        """Append one entry; return the oldest entry dropped by the cap."""

        if input_id:
            self._items = [item for item in self._items if item.input_id != input_id]
        self._items.append(
            DeferredInput(
                input_id=str(input_id or ""),
                text=str(text or ""),
                reason=str(reason or ""),
                ts=int(time.time() * 1000),
                source=source,
            )
        )
        dropped: DeferredInput | None = None
        while len(self._items) > self._limit:
            dropped = self._items.pop(0)
        return dropped

    def clear(self, entries: tuple[DeferredInput, ...] | None = None) -> int:
        """Consume a reviewed snapshot without removing later arrivals."""
        count = len(self._items)
        if entries is None:
            self._items.clear()
        else:
            consumed = {id(item) for item in entries}
            self._items = [item for item in self._items if id(item) not in consumed]
        count -= len(self._items)
        return count

    def snapshot(self) -> tuple[DeferredInput, ...]:
        return tuple(self._items)

    def __len__(self) -> int:
        return len(self._items)
