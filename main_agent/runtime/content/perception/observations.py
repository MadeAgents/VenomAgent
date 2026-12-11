# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from main_agent.contracts import BrainInput
from main_agent.runtime.content.memory.coverage import frame_keys

# Decision-triggering inputs ride a dedicated lane so the consumer can
# coalesce a backlog to its newest item in one non-blocking drain.
_USER_TRIGGERS = frozenset({"speech_final", "text", "manual"})


def visual_received_at_ms(observation: BrainInput) -> int:
    """Use server receipt time for freshness; keep source timestamps intact."""

    return int(observation.metadata.get("received_timestamp_ms") or observation.timestamp_ms or 0)


def event_visual_batch(
    source: BrainInput | None, frames: tuple[BrainInput, ...], *, count: int,
) -> tuple[BrainInput, ...]:
    """Pin a semantic event's immutable evidence as this turn's final frame."""
    frame_id = str(source.metadata.get("event_frame_id") or "") if source else ""
    if not frame_id:
        return frames
    if source.image is None or source.image.id != frame_id:
        raise ValueError("Event evidence does not match event_frame_id")
    capture_id = str(source.metadata.get("capture_id") or "")
    source_id = str(source.metadata.get("capture_source_id") or "")
    prior = [item for item in frames if item.image is not None
             and item.session_id == source.session_id and item.timestamp_ms <= source.timestamp_ms
             and str(item.metadata.get("capture_id") or item.image.id) != capture_id
             and (not source_id or item.metadata.get("capture_source_id") == source_id)]
    prior.sort(key=lambda item: (item.timestamp_ms, visual_received_at_ms(item)))
    limit = max(1, int(count))
    return (*prior[-(limit - 1):], source) if limit > 1 else (source,)


@dataclass
class ObservationSubscription:
    """A non-blocking mailbox with separate semantic and latest-frame lanes.

    User inputs get their own bounded lane (``user_lane_size``, drop-oldest):
    the interaction brain drains it wholesale and gates only the newest
    entry, so a speech burst can never pile up into a serial gate backlog.
    """

    event_queue_size: int = 32
    user_lane_size: int = 6
    _events: asyncio.Queue[BrainInput] = field(init=False)
    _pending_user: deque[BrainInput] = field(init=False)
    _latest_frame: BrainInput | None = field(default=None, init=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    dropped_events: int = field(default=0, init=False)
    dropped_user_events: int = field(default=0, init=False)
    coalesced_frames: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._events = asyncio.Queue(maxsize=max(1, self.event_queue_size))
        self._pending_user = deque(maxlen=max(1, self.user_lane_size))

    def offer(self, observation: BrainInput) -> None:
        if observation.trigger == "frame" and not observation.metadata.get("visual_event_id"):
            if self._latest_frame is not None:
                self.coalesced_frames += 1
            self._latest_frame = observation
        elif observation.trigger in _USER_TRIGGERS:
            before = len(self._pending_user)
            self._pending_user.append(observation)
            if len(self._pending_user) <= before:
                self.dropped_user_events += 1
        else:
            if self._events.full():
                try:
                    self._events.get_nowait()
                    self.dropped_events += 1
                except asyncio.QueueEmpty:
                    pass
            self._events.put_nowait(observation)
        self._wake.set()

    def drain_pending_user(self) -> tuple[BrainInput, ...]:
        """Take every queued user input, oldest first; never blocks."""

        items = tuple(self._pending_user)
        self._pending_user.clear()
        return items

    def discard_frame_if(self, predicate: Callable[[BrainInput], bool]) -> bool:
        """Discard a pending wake without changing the shared visual cache."""
        if self._latest_frame is not None and predicate(self._latest_frame):
            self._latest_frame = None
            return True
        return False

    async def get(self) -> BrainInput:
        while True:
            if self._pending_user:
                return self._pending_user.popleft()
            try:
                return self._events.get_nowait()
            except asyncio.QueueEmpty:
                pass
            if self._latest_frame is not None:
                frame = self._latest_frame
                self._latest_frame = None
                return frame
            self._wake.clear()
            if not self.empty():
                self._wake.set()
                continue
            await self._wake.wait()

    def empty(self) -> bool:
        return (
            not self._pending_user
            and self._events.empty()
            and self._latest_frame is None
        )


class ObservationHub:
    """Own input content, visual windows and semantic input mailboxes."""

    def __init__(
        self,
        *,
        visual_window_size: int = 9,
        retained_visual_size: int = 25,
        retained_visual_policy: str = "rolling",
        retained_visual_keep: int = 5,
        subscriber_queue_size: int = 32,
        user_lane_size: int = 6,
    ) -> None:
        self._visuals: deque[BrainInput] = deque(maxlen=max(1, visual_window_size))
        self.retained_visual_policy = retained_visual_policy
        self._retained_visual_size = max(1, retained_visual_size)
        self._retained_visual_keep = max(1, retained_visual_keep)
        self._visual_cutoffs: dict[str, int] = {}
        self._retained_visuals: deque[BrainInput] = deque(
            maxlen=self._retained_visual_size if retained_visual_policy == "rolling" else None)
        self._inputs: deque[BrainInput] = deque(maxlen=max(8, subscriber_queue_size))
        self._queue_size = max(1, subscriber_queue_size)
        self._user_lane_size = max(1, user_lane_size)
        self._subscriptions: list[ObservationSubscription] = []
        self._published = 0
        self.visual_revision = 0
        self._visual_waiters: set[asyncio.Future] = set()
        self._person_presence: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}

    def update_person_presence(self, observation: BrainInput) -> None:
        snapshot = observation.metadata.get("person_presence")
        if not isinstance(snapshot, dict):
            return
        key = (observation.session_id, str(snapshot.get("source_id") or "default"))
        previous = self._person_presence.get(key)
        if previous and snapshot.get("timestamp_ms", 0) < previous[1].get("timestamp_ms", 0):
            return
        self._person_presence[key] = (visual_received_at_ms(observation), snapshot)

    def person_presence(self, session_id: str, *, now_ms: int | None = None,
                        max_age_ms: int = 3000) -> dict[str, Any] | None:
        sources = [value for key, value in self._person_presence.items() if key[0] == session_id]
        if not sources:
            return None  # Legacy callers still render people from their latest frame.
        now_ms = int(time.time() * 1000) if now_ms is None else now_ms
        fresh = [(received, snapshot) for received, snapshot in sources
                 if 0 <= now_ms - received <= max_age_ms and snapshot.get("available")]
        faces = []
        for received, snapshot in fresh:
            for face in snapshot.get("faces", ()):
                faces.append({**face, "last_seen_age_ms":
                              int(face.get("last_seen_age_ms") or 0) + now_ms - received})
        return {"available": bool(fresh), "faces": faces}

    def subscribe(self) -> ObservationSubscription:
        subscription = ObservationSubscription(event_queue_size=self._queue_size, user_lane_size=self._user_lane_size)
        self._subscriptions.append(subscription)
        return subscription

    def unsubscribe(self, subscription: ObservationSubscription) -> None:
        try:
            self._subscriptions.remove(subscription)
        except ValueError:
            return

    def visual_window(self) -> tuple[BrainInput, ...]:
        return tuple(self._visuals)

    def _visual_updated(self) -> None:
        self.visual_revision += 1
        for waiter in tuple(self._visual_waiters):
            if not waiter.done():
                waiter.set_result(self.visual_revision)

    async def wait_visual(self, revision: int) -> int:
        """Internal condition for tool-boundary frame waits; no routed event."""
        if revision != self.visual_revision:
            return self.visual_revision
        waiter = asyncio.get_running_loop().create_future()
        self._visual_waiters.add(waiter)
        try:
            if revision != self.visual_revision and not waiter.done():
                waiter.set_result(self.visual_revision)
            return await waiter
        finally:
            self._visual_waiters.discard(waiter)

    def retained_visuals(self) -> tuple[BrainInput, ...]:
        """Representative frames kept across Interaction turns."""

        return tuple(self._retained_visuals)

    def configure_retained_visuals(self, *, policy: str, hard_images: int, keep_images: int) -> None:
        """Apply a policy switch when an Agent reuses a stopped session's hub."""
        self.retained_visual_policy = policy
        self._retained_visual_size = max(1, hard_images)
        self._retained_visual_keep = max(1, keep_images)
        self._retained_visuals = deque(self._retained_visuals,
            maxlen=self._retained_visual_size if policy == "rolling" else None)
        if policy == "epoch":
            for session in {f.session_id for f in self._retained_visuals}:
                lane = [f for f in self._retained_visuals if f.session_id == session]
                if len(lane) > self._retained_visual_size:
                    self.prune_retained_visuals(session, lane[-self._retained_visual_keep - 1].timestamp_ms)

    def visual_batch(
        self,
        *,
        anchor_timestamp_ms: int,
        count: int,
        max_age_ms: int,
        session_id: str = "default",
        source_id: str = "",
    ) -> tuple[BrainInput, ...]:
        """Return the newest clip received at or before the server-time anchor.

        Frames arriving after the trigger never leak into its model request.
        A time bound prevents stale frames from being presented as a short
        video when the camera or upstream sampler has paused.
        """

        anchor = int(anchor_timestamp_ms or 0)
        limit = max(1, int(count))
        oldest = anchor - max(1, int(max_age_ms)) if anchor else 0
        selected = [
            item
            for item in self._visuals
            if item.image is not None
            and str(item.session_id or "default") == str(session_id or "default")
            and (not source_id or str(item.metadata.get("capture_source_id") or "") == source_id)
            and (not anchor or visual_received_at_ms(item) <= anchor)
            and (not oldest or visual_received_at_ms(item) >= oldest)
        ]
        selected.sort(key=visual_received_at_ms)
        return tuple(selected[-limit:])

    def retain_visual(self, observation: BrainInput | None) -> None:
        """Keep only a turn's final frame as durable Interaction context."""

        if observation is None or observation.image is None:
            return
        if (self.retained_visual_policy == "epoch" and
                observation.timestamp_ms <= self._visual_cutoffs.get(observation.session_id, -1)):
            return
        ref = str(observation.image.id or "")
        if ref and any(
            item.image is not None and str(item.image.id or "") == ref
            and item.session_id == observation.session_id
            for item in self._retained_visuals
        ):
            return
        self._retained_visuals.append(observation)
        if self.retained_visual_policy == "epoch":
            lane = [i for i in self._retained_visuals if i.session_id == observation.session_id]
            if len(lane) > self._retained_visual_size:
                # Emergency bound if a consumer stops building prompts; still batch, never roll.
                self.prune_retained_visuals(observation.session_id,
                    lane[-self._retained_visual_keep - 1].timestamp_ms)

    def prune_retained_visuals(self, session_id: str, cutoff_ms: int) -> None:
        self._visual_cutoffs[session_id] = max(cutoff_ms, self._visual_cutoffs.get(session_id, -1))
        self._retained_visuals = deque(i for i in self._retained_visuals
            if i.session_id != session_id or i.timestamp_ms > self._visual_cutoffs[session_id])

    def prune_summarized_visuals(self, session_id: str, refs: set[str]) -> None:
        self._retained_visuals = deque(i for i in self._retained_visuals
            if i.session_id != session_id or i.image is None or not frame_keys(i.image.id, i.session_id, i.metadata) & refs)

    def recent_inputs(self) -> tuple[BrainInput, ...]:
        return tuple(self._inputs)

    def subscription_count(self) -> int:
        return len(self._subscriptions)

    def snapshot(self) -> dict[str, int]:
        return {
            "published": self._published,
            "visual_window_size": len(self._visuals),
            "retained_visual_count": len(self._retained_visuals),
            "recent_input_count": len(self._inputs),
            "input_subscribers": self.subscription_count(),
            "queued_events": sum(item._events.qsize() for item in self._subscriptions),
            "queued_user_events": sum(
                len(item._pending_user) for item in self._subscriptions
            ),
            "coalesced_frames": sum(item.coalesced_frames for item in self._subscriptions),
            "dropped_events": sum(item.dropped_events for item in self._subscriptions),
            "dropped_user_events": sum(
                item.dropped_user_events for item in self._subscriptions
            ),
        }

    async def publish_visual_sample(self, observation: BrainInput) -> None:
        """Refresh content and tool-boundary waiters without a public event."""

        if observation.trigger != "frame" or observation.image is None:
            raise ValueError("visual samples require a frame BrainInput with image")
        self._published += 1
        self._visuals.append(observation)
        self._visual_updated()

    def update_visual_sample(self, observation: BrainInput) -> BrainInput | None:
        """Enrich live and retained copies of a capture without resampling it."""
        capture_id = str(observation.metadata.get("capture_id") or "")
        updated_sample = None
        for lane in (self._visuals, self._retained_visuals):
            for index, old in enumerate(lane):
                same_capture = (str(old.metadata.get("capture_id") or "") == capture_id
                                if capture_id else old.image is not None and observation.image is not None
                                and old.image.id == observation.image.id)
                if (same_capture and old.session_id == observation.session_id
                        and str(old.metadata.get("capture_source_id") or "")
                        == str(observation.metadata.get("capture_source_id") or "")):
                    updated = replace(observation, input_id=old.input_id, timestamp_ms=old.timestamp_ms,
                        metadata={**old.metadata, "visual_sample_update": True,
                                  "received_timestamp_ms": visual_received_at_ms(old)})
                    lane[index] = updated
                    if updated_sample is None:
                        updated_sample = updated
        if updated_sample is not None:
            self._visual_updated()
        return updated_sample

    async def publish(self, observation: BrainInput) -> None:
        """Publish without waiting for a consumer or accumulating raw frames."""

        self._published += 1
        self.update_person_presence(observation)
        if observation.metadata.get("person_presence_update"):
            return

        if (observation.trigger == "frame" and observation.image is not None
                and not observation.metadata.get("event_frame_id")):
            # Compatibility for standalone Runtime callers. MainAgent's live
            # path uses publish_visual_sample so samples never share the
            # semantic event queue with their lightweight trigger.
            self._visuals.append(observation)
            self._visual_updated()
        elif (
            observation.trigger in {"speech_final", "text", "manual"}
            and str(observation.metadata.get("retention") or "durable") != "turn"
        ):
            self._inputs.append(observation)

        if observation.metadata.get("decision_eligible") is not False:
            for subscription in tuple(self._subscriptions):
                subscription.offer(observation)
