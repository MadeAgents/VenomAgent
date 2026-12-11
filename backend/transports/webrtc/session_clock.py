# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Map RTP media timestamps onto one monotonic session timeline."""

from __future__ import annotations

import threading
import time
from fractions import Fraction


class SessionClock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._anchor_media_sec: float | None = None
        self._anchor_wall_ms = 0
        self._last_ms = 0

    def normalize(
        self,
        pts: int | None,
        time_base: Fraction | float | None,
        *,
        arrival_ms: int | None = None,
    ) -> int:
        now_ms = int(arrival_ms if arrival_ms is not None else time.time() * 1000)
        media_sec = None
        if pts is not None and time_base is not None:
            media_sec = float(pts * time_base)
        with self._lock:
            if media_sec is None:
                candidate = now_ms
            else:
                if self._anchor_media_sec is None:
                    self._anchor_media_sec = media_sec
                    self._anchor_wall_ms = now_ms
                candidate = self._anchor_wall_ms + int(
                    round((media_sec - self._anchor_media_sec) * 1000)
                )
            candidate = max(candidate, self._last_ms)
            self._last_ms = candidate
            return candidate
