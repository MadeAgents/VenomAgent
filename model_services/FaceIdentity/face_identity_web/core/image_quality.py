# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded asynchronous image checks shared by every gallery write path."""
from __future__ import annotations

import hashlib
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable


class ImageQualityError(ValueError):
    """No approved samples are available. Callers must not bypass the gate."""


@dataclass(frozen=True)
class QualityDecision:
    passed: bool
    reason: str
    retryable: bool = False


@dataclass
class _Entry:
    future: Future
    created_at: float


class ImageQualityGate:
    def __init__(self, check: Callable[[bytes], QualityDecision], *, workers=2,
                 capacity=32, cache_size=512, retry_sec=30.0, cache_ttl_sec=300.0):
        self._check = check
        self._executor = ThreadPoolExecutor(max_workers=max(1, workers),
                                            thread_name_prefix="face-quality")
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self.capacity = max(1, capacity)
        self.cache_size = max(self.capacity, cache_size)
        self.retry_sec = retry_sec
        self.cache_ttl_sec = cache_ttl_sec
        self._closed = False

    def _run(self, image: bytes) -> QualityDecision:
        try:
            decision = self._check(image)
            if not isinstance(decision, QualityDecision):
                return QualityDecision(False, "invalid_quality_response", True)
            return decision
        except Exception:
            # Never expose credentials, image bytes, URLs or raw HTTP errors.
            return QualityDecision(False, "quality_service_unavailable", True)

    def _offer(self, image: bytes) -> Future | None:
        key = hashlib.sha256(image).hexdigest()
        now = time.monotonic()
        with self._lock:
            if self._closed:
                return None
            entry = self._entries.get(key)
            if entry is not None:
                if not entry.future.done():
                    return entry.future
                decision = entry.future.result()
                ttl = self.retry_sec if decision.retryable else self.cache_ttl_sec
                if now - entry.created_at < ttl:
                    self._entries.move_to_end(key)
                    return entry.future
                del self._entries[key]
            if sum(not entry.future.done() for entry in self._entries.values()) >= self.capacity:
                return None
            while len(self._entries) >= self.cache_size:
                completed = next((k for k, item in self._entries.items() if item.future.done()), None)
                if completed is None:
                    return None
                del self._entries[completed]
            future = self._executor.submit(self._run, bytes(image))
            self._entries[key] = _Entry(future, now)
            return future

    def filter_samples(self, embeddings, images, *, minimum=1, wait_sec=0.0):
        """Keep image/embedding pairs together; never approve missing images.

        Automatic enrolment uses wait_sec=0. Manual registration may wait outside
        tracker/store locks, then revalidate its generation before committing.
        """
        if len(embeddings) != len(images) or not embeddings:
            raise ImageQualityError("quality_missing_sample_image")
        pairs = []
        for embedding, image in zip(embeddings, images, strict=True):
            if embedding is None or not image:
                continue
            pairs.append((embedding, image, self._offer(bytes(image))))
        futures = [future for _, _, future in pairs if future is not None]
        if wait_sec > 0 and futures:
            wait(futures, timeout=wait_sec)
        approved = [(embedding, image) for embedding, image, future in pairs
                    if future is not None and future.done() and future.result().passed]
        if len(approved) < minimum:
            pending = any(future is None or not future.done() for _, _, future in pairs)
            raise ImageQualityError("quality_check_pending" if pending else "quality_not_approved")
        return [pair[0] for pair in approved], [pair[1] for pair in approved]

    def snapshot(self):
        with self._lock:
            entries = list(self._entries.values())
            pending = sum(not entry.future.done() for entry in entries)
            passed = sum(entry.future.done() and entry.future.result().passed for entry in entries)
            return {"pending": pending, "approved_cached": passed,
                    "rejected_cached": len(entries) - pending - passed,
                    "result_reasons": dict(Counter(entry.future.result().reason
                                                   for entry in entries if entry.future.done())),
                    "capacity": self.capacity, "closed": self._closed}

    def close(self):
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)
