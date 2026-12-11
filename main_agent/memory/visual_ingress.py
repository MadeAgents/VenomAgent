# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Account for captures already accepted but still in asynchronous Perception.

The tracker keeps in-flight captures and at most 128 failed/discarded outcomes.
A query freezes its capture set once; later arrivals never extend the wait or
become part of its observation whitelist. Successful captures leave no history.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class _Capture:
    sequence: int
    capture_id: str
    source_id: str
    session_id: str
    timestamp_ms: int
    status: str = "pending"
    reason: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return self.source_id, self.session_id, self.capture_id

    @property
    def observation_id(self) -> str:
        return f"object:{self.source_id}:{self.session_id}:{self.capture_id}"


@dataclass(frozen=True)
class IngressTicket:
    cutoff_seq: int
    end_ms: int
    ingress_seq: int
    captures: tuple[_Capture, ...]


class VisualIngressTracker:
    def __init__(self) -> None:
        self._next_seq = 0
        self._pending: dict[tuple[str, str, str], _Capture] = {}
        self._recent_failures: deque[_Capture] = deque(maxlen=128)
        self._changed = asyncio.Event()

    def start(
        self, capture_id: str, *, source_id: str,
        session_id: str = "default", timestamp_ms: int,
    ) -> None:
        key = (str(source_id), str(session_id or "default"), str(capture_id))
        if key in self._pending:
            return
        self._next_seq += 1
        self._pending[key] = _Capture(self._next_seq, key[2], key[0], key[1], int(timestamp_ms))

    def finish(self, capture_id: str, *, source_id: str, session_id: str = "default",
               status: str = "published", reason: str = "") -> None:
        capture = self._pending.pop((str(source_id), str(session_id or "default"), str(capture_id)), None)
        if capture is not None:
            capture.status, capture.reason = status, reason
            if status in {"failed", "discarded"}:
                self._recent_failures.append(capture)
        self._changed.set()

    def finish_pending(self, *, reason: str = "perception_closed") -> None:
        for capture in tuple(self._pending.values()):
            self.finish(capture.capture_id, source_id=capture.source_id,
                        session_id=capture.session_id, status="discarded", reason=reason)

    def freeze(self, intent: dict[str, Any], *, cutoff_seq: int, now_ms: int) -> IngressTicket:
        start_ms = int(intent.get("start_ms") or 0)
        end_ms = min(int(intent.get("end_ms") or now_ms), int(now_ms))
        source = str(intent.get("source_id") or "")
        session = str(intent.get("session_id") or "")
        captures = tuple(capture for capture in (*self._recent_failures, *self._pending.values())
                         if capture.timestamp_ms <= end_ms
                         and (not start_ms or capture.timestamp_ms >= start_ms)
                         and (not source or capture.source_id == source)
                         and (not session or capture.session_id == session))
        return IngressTicket(int(cutoff_seq), end_ms, self._next_seq, captures)

    async def settle(self, ticket: IngressTicket, *, wait_ms: int = 0) -> dict[str, Any]:
        deadline = time.monotonic() + max(0, int(wait_ms)) / 1000
        while True:
            pending = [capture for capture in ticket.captures
                       if self._pending.get(capture.key) is capture]
            remaining = deadline - time.monotonic()
            if not pending or remaining <= 0:
                break
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                break
        pending = [capture for capture in ticket.captures if self._pending.get(capture.key) is capture]
        finished = [capture for capture in ticket.captures if capture.status == "published"]
        failures = [capture for capture in ticket.captures if capture.status in {"failed", "discarded"}]
        coverage_lost = sum(capture.status == "discarded" and capture.reason not in {
            "brain_rate_limited", "brain_image_disabled", "unchanged_without_sink",
        } for capture in failures)
        failed = sum(c.status == "failed" for c in failures)
        return {
            "cutoff_seq": ticket.cutoff_seq,
            "end_ms": ticket.end_ms,
            "ingress_cutoff_seq": ticket.ingress_seq,
            "status": "ingress_pending" if pending else "ingress_partial" if failed or coverage_lost else "ingress_settled",
            "accepted_before_cutoff": len(ticket.captures),
            "finished": len(finished),
            "pending": len(pending),
            "failed": failed,
            "discarded": sum(c.status == "discarded" for c in failures),
            "coverage_lost": coverage_lost,
            "terminal_captures": [{"capture_id": c.capture_id, "source_id": c.source_id,
                                   "timestamp_ms": c.timestamp_ms, "status": c.status, "reason": c.reason}
                                  for c in failures],
            "pending_capture_ids": [capture.capture_id for capture in pending],
            "include_observation_ids": [capture.observation_id for capture in finished],
            # Later arrival count is diagnostic only, never part of this query.
            "arrived_after_cutoff": max(0, self._next_seq - ticket.ingress_seq),
        }
