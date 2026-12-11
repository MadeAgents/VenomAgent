# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Any, Literal

from main_agent.contracts import BrainInput


SchedulingType = Literal["unprotected", "protected", "priority_speech"]

_SCHEDULING_RANKS: dict[str, int] = {
    "unprotected": 0,
    "protected": 1,
    "priority_speech": 2,
}
_DECISION_TRIGGERS = frozenset({"speech_final", "text", "manual"})


class RuntimeIngress:
    """The sole Perception-to-Runtime queue consumer.

    Decision-triggering inputs compete for the interaction decision slot by
    scheduling type (unprotected < protected < priority_speech), read from the
    perception annotation ``metadata["scheduling_type"]`` with trigger-based
    defaults. The slot's current holder is owned by Runtime dispatch:
    user-input turns hold their annotated rank, while every internally
    generated wake (task_review, mission/state reviews) holds the slot
    at env-level unprotected — so a user instruction preempts them.

    While a decision holds the slot, a lower-rank input is dropped from
    dispatch but kept in context (observations, timeline, memory) with a
    ``deferred`` marker, without a model turn or tool call.
    Ingress never cancels the running turn itself: user-class
    (protected) inputs are exempt from mutual deferral and pass straight
    through, and whether the running turn is cancelled is decided after the
    input gate inside the interaction brain — a gate submit barges in (cancels
    the turn, pools displaced inputs for recall review), defer/drop leave the
    turn untouched, and stop intents are cancelled deterministically by the
    service's stop path.

    Frames never enter this arbitration: already deduped and rate-capped
    upstream, a frame is pure refresh context and is admitted straight into
    observations/timeline/memory, busy slot or not. Whether a frame also earns
    a turn is each consumer's own call — the subscription layer keeps only
    the newest frame for a busy brain, and the interaction service coalesces
    pending visual wakes, so a busy period ends with exactly one visual turn
    on the freshest picture.
    """

    def __init__(self, event_q: asyncio.Queue[Any], runtime: Any) -> None:
        self._event_q = event_q
        self._runtime = runtime
        self._active_type: SchedulingType | None = None

    @property
    def active_scheduling_type(self) -> SchedulingType | None:
        return self._active_type

    def snapshot(self) -> dict[str, Any]:
        return {"active_scheduling_type": self._active_type}

    async def run(self) -> None:
        while True:
            message = await self._event_q.get()
            if message is None:
                return
            if isinstance(message, BrainInput):
                await self.accept(message)

    async def accept(self, brain_input: BrainInput) -> None:
        if brain_input.metadata.get("system_origin") and brain_input.metadata.get("asr_health"):
            await self._runtime.accept_input(brain_input)
            offer = getattr(getattr(self._runtime, "interaction", None), "offer_asr_health", None)
            if callable(offer):
                offer(brain_input)
            return
        if brain_input.trigger == "frame":
            # A frame is refresh context, never a slot contender: it arrives
            # already deduped and rate-capped, so it refreshes the shared
            # observations unconditionally — busy brains read it through the
            # visual window, and consumer-side wake coalescing keeps each
            # one on the newest picture only.
            await self._runtime.accept_input(brain_input)
            return
        if brain_input.trigger not in _DECISION_TRIGGERS:
            await self._runtime.accept_input(brain_input)
            return
        # Runtime schedules all completed user modalities as one class while
        # retaining the capture-level trigger for context and observability.
        brain_input = replace(brain_input, metadata={
            **brain_input.metadata,
            "runtime_trigger": "user_input",
            "source_trigger": brain_input.trigger,
        })
        incoming = _scheduling_type_for(brain_input)
        active = self._refresh_active()
        # Only real user inputs (speech/text/manual) reach this arbitration,
        # and only they can pass a busy slot held by their own class.
        same_user_class = incoming == "protected" and active == "protected"
        if (
            active is not None
            and _SCHEDULING_RANKS[incoming] <= _SCHEDULING_RANKS[active]
            and not same_user_class
        ):
            await self._defer(brain_input, reason=f"blocked_by_{active}")
            return
        # No preemption here: cancelling the running turn is decided after the
        # input gate inside the interaction brain — a gate submit barges in,
        # defer/drop leave the running turn untouched, and stop intents are
        # cancelled deterministically by the service's stop path.
        self._active_type = incoming
        await self._runtime.accept_input(brain_input)

    async def _defer(self, brain_input: BrainInput, *, reason: str) -> None:
        annotated = replace(brain_input, metadata={
            **brain_input.metadata,
            "deferred": {"reason": reason, "deferred_at_ms": _now_ms()},
        })
        # The blocked input stays visible in observations, timeline and memory;
        # only the model turn is skipped (InteractionBrain ignores deferred).
        await self._runtime.accept_input(annotated)
        self._emit_observability("input_deferred", brain_input, {
            "reason": reason,
            "text": _text(brain_input),
        })

    def _refresh_active(self) -> SchedulingType | None:
        dispatch = getattr(self._runtime, "dispatch", None)
        snapshot = getattr(dispatch, "snapshot", None)
        busy = False
        running = ""
        if callable(snapshot):
            try:
                state = snapshot()
                if isinstance(state, dict):
                    busy = bool(
                        state.get("decision_active")
                        or int(state.get("queued_turns") or 0) > 0
                        or int(state.get("queued_reminder_turns") or 0) > 0
                    )
                    running = str(state.get("decision_scheduling_type") or "")
            except Exception:
                # Degrade to pass-through instead of deferring everything when
                # activity cannot be determined.
                busy = False
        if not busy:
            self._active_type = None
        elif running in _SCHEDULING_RANKS:
            self._active_type = running  # type: ignore[assignment]
        else:
            # Busy without a declarable running turn (queue backlog between
            # turns): treat the slot as env-level so user input preempts.
            self._active_type = "unprotected"
        return self._active_type

    def _emit_observability(
        self,
        event_type: str,
        brain_input: BrainInput | None,
        data: dict[str, Any],
    ) -> None:
        observability = getattr(self._runtime, "observability", None)
        emit = getattr(observability, "emit", None)
        if not callable(emit):
            return
        try:
            emit(
                event_type,
                scope="runtime",
                session_id=brain_input.session_id if brain_input is not None else "default",
                data=data,
            )
        except Exception:
            pass


def _scheduling_type_for(brain_input: BrainInput) -> SchedulingType:
    annotated = str(brain_input.metadata.get("scheduling_type") or "").strip()
    if annotated in _SCHEDULING_RANKS:
        return annotated  # type: ignore[return-value]
    if brain_input.metadata.get("stop_intent"):
        return "priority_speech"
    if brain_input.trigger in _DECISION_TRIGGERS:
        return "protected"
    return "unprotected"


def _text(brain_input: BrainInput) -> str:
    return (
        str(brain_input.text.value or "").strip()
        if brain_input.text is not None
        else ""
    )


def _now_ms() -> int:
    return int(time.time() * 1000)
