# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Literal

from main_agent.contracts import AudioBufferRef
from main_agent.perception.asr.contracts import AsrSignal

from .contracts import GateDecision, IntentDecision, SchedulingType


PrioritySpeechPhase = Literal["capturing", "draining"]


@dataclass
class PrioritySpeechInteraction:
    capture_id: str
    session_id: str
    start_ms: int
    phase: PrioritySpeechPhase = "capturing"
    release_ms: int = 0
    signals: deque[AsrSignal] = field(default_factory=lambda: deque(maxlen=5))
    rejected_final_count: int = 0
    open_utterance_start_ms: int = 0


class PriorityGate:
    """Assign scheduler types and track browser priority-speech windows."""

    def __init__(
        self,
        *,
        window_margin_ms: int = 250,
        user_speech_type: Literal["unprotected", "protected"] = "protected",
    ) -> None:
        self._window_margin_ms = max(0, int(window_margin_ms))
        self._user_speech_type = user_speech_type
        self._interactions: dict[str, PrioritySpeechInteraction] = {}
        self._released_interactions: dict[str, PrioritySpeechInteraction] = {}

    def begin_priority_speech(
        self,
        *,
        session_id: str,
        capture_id: str,
        timestamp_ms: int,
    ) -> GateDecision:
        self._released_interactions.pop(session_id, None)
        self._interactions[session_id] = PrioritySpeechInteraction(
            capture_id=capture_id,
            session_id=session_id,
            start_ms=int(timestamp_ms),
        )
        return self._control_decision("start", capture_id)

    def end_priority_speech(
        self,
        *,
        session_id: str,
        capture_id: str,
        timestamp_ms: int,
    ) -> GateDecision:
        interaction = self._interactions.get(session_id)
        if interaction is not None and interaction.capture_id == capture_id:
            interaction.phase = "draining"
            interaction.release_ms = max(interaction.start_ms, int(timestamp_ms))
        return self._control_decision("end", capture_id)

    def commit_priority_speech(
        self,
        *,
        session_id: str,
        capture_id: str,
    ) -> tuple[GateDecision, AsrSignal | None]:
        interaction = self._interactions.get(session_id)
        if interaction is None or interaction.capture_id != capture_id:
            return self._control_decision("release", capture_id), None
        self._interactions.pop(session_id, None)
        self._released_interactions[session_id] = interaction
        return self._control_decision("release", capture_id), _combined_signal(interaction)

    def phase_for(self, session_id: str) -> PrioritySpeechPhase | None:
        interaction = self._interactions.get(session_id)
        return interaction.phase if interaction is not None else None

    def capture_id_for(self, session_id: str) -> str:
        interaction = self._interactions.get(session_id)
        return interaction.capture_id if interaction is not None else ""

    def has_accepted_finals(self, session_id: str) -> bool:
        interaction = self._interactions.get(session_id)
        return bool(interaction and interaction.signals)

    def awaiting_final(self, session_id: str) -> bool:
        interaction = self._interactions.get(session_id)
        return bool(interaction and interaction.open_utterance_start_ms)

    def should_drop_audio(self, *, session_id: str, timestamp_ms: int) -> bool:
        interaction = self._interactions.get(session_id)
        return bool(
            interaction
            and interaction.phase == "draining"
            and int(timestamp_ms) > interaction.release_ms
        )

    def accept_asr(self, signal: AsrSignal) -> bool:
        interaction = self._matching_interaction(
            session_id=signal.session_id,
            timestamp_ms=signal.timestamp_ms,
            start_timestamp_ms=signal.start_timestamp_ms,
        )
        if interaction is None:
            return False
        if signal.metadata.get("capture_id") != interaction.capture_id:
            return False
        if signal.kind == "speech_start":
            interaction.open_utterance_start_ms = int(
                signal.start_timestamp_ms or signal.timestamp_ms
            )
        elif signal.kind == "speech_partial":
            if not interaction.open_utterance_start_ms:
                interaction.open_utterance_start_ms = int(
                    signal.start_timestamp_ms or signal.timestamp_ms
                )
        elif signal.kind in {"speech_stopped", "speech_aborted"}:
            # Lifecycle closure must reach Brain even for priority capture, so
            # update the reservation here but do not consume the signal.
            interaction.open_utterance_start_ms = 0
        elif signal.kind == "speech_final":
            interaction.open_utterance_start_ms = 0
            if signal.metadata.get("decision_eligible") is False:
                interaction.rejected_final_count += 1
            elif signal.text.strip():
                interaction.signals.append(signal)
        return signal.kind in {"speech_start", "speech_partial", "speech_final"}

    def classify(
        self,
        *,
        source_role: str,
        event_kind: str,
        timestamp_ms: int,
        start_timestamp_ms: int = 0,
        intent: IntentDecision | None = None,
        decision_eligible: bool = True,
    ) -> GateDecision:
        del timestamp_ms, start_timestamp_ms
        scheduling_type: SchedulingType = (
            "priority_speech"
            if intent is not None and intent.is_stop
            else "protected" if source_role == "user" else "unprotected"
        )
        return GateDecision(
            source_role=source_role,
            scheduling_type=scheduling_type,
            decision_eligible=decision_eligible,
            reason=(
                "stop_intent"
                if intent is not None and intent.is_stop
                else f"{source_role}_{event_kind}"
            ),
            metadata=(
                {"local_intent": "stop", "intent_rule": intent.matched_rule}
                if intent is not None and intent.is_stop
                else {}
            ),
        )

    def classify_asr(
        self,
        *,
        session_id: str,
        event_kind: str,
        timestamp_ms: int,
        start_timestamp_ms: int,
        intent: IntentDecision,
        decision_eligible: bool,
    ) -> GateDecision:
        interaction = self._matching_interaction(
            session_id=session_id,
            timestamp_ms=timestamp_ms,
            start_timestamp_ms=start_timestamp_ms,
        )
        released = (
            self._matching_released_interaction(
                session_id=session_id,
                start_timestamp_ms=start_timestamp_ms,
            )
            if interaction is None and event_kind == "speech_final"
            else None
        )
        owner = interaction or released
        if owner is not None or intent.is_stop:
            metadata = {
                "capture_id": owner.capture_id if owner is not None else "",
            }
            if released is not None:
                metadata["priority_speech_late_final"] = True
            if intent.is_stop:
                metadata.update({
                    "local_intent": "stop",
                    "intent_rule": intent.matched_rule,
                })
            return GateDecision(
                source_role="user",
                scheduling_type="priority_speech",
                decision_eligible=decision_eligible,
                reason="priority_speech" if owner is not None else "stop_intent",
                metadata=metadata,
            )
        return GateDecision(
            source_role="user",
            scheduling_type=self._user_speech_type,
            decision_eligible=decision_eligible,
            reason=f"user_{event_kind}",
        )

    def _matching_interaction(
        self,
        *,
        session_id: str,
        timestamp_ms: int,
        start_timestamp_ms: int,
    ) -> PrioritySpeechInteraction | None:
        interaction = self._interactions.get(session_id)
        if interaction is None:
            return None
        start_ms = int(start_timestamp_ms or timestamp_ms)
        end_ms = int(timestamp_ms or start_ms)
        if end_ms + self._window_margin_ms < interaction.start_ms:
            return None
        if (
            interaction.phase == "draining"
            and start_ms > interaction.release_ms
        ):
            return None
        return interaction

    def _matching_released_interaction(
        self,
        *,
        session_id: str,
        start_timestamp_ms: int,
    ) -> PrioritySpeechInteraction | None:
        interaction = self._released_interactions.get(session_id)
        if interaction is None or interaction.release_ms <= 0:
            return None
        start_ms = int(start_timestamp_ms or 0)
        if start_ms < interaction.start_ms:
            return None
        if start_ms > interaction.release_ms:
            return None
        return interaction

    @staticmethod
    def _control_decision(action: str, capture_id: str) -> GateDecision:
        return GateDecision(
            source_role="user",
            scheduling_type="priority_speech",
            decision_eligible=False,
            reason=f"priority_speech_{action}",
            metadata={
                "capture_id": capture_id,
                "reservation_action": action,
            },
        )


def _combined_signal(interaction: PrioritySpeechInteraction) -> AsrSignal | None:
    signals = tuple(interaction.signals)
    if not signals:
        return None
    first = signals[0]
    last = signals[-1]
    fragments = [
        {
            "text": signal.text.strip(),
            "timestamp_ms": signal.timestamp_ms,
            "start_timestamp_ms": signal.start_timestamp_ms,
            "end_timestamp_ms": signal.end_timestamp_ms,
        }
        for signal in signals
        if signal.text.strip()
    ]
    metadata = dict(last.metadata)
    metadata.update({
        "capture_id": interaction.capture_id,
        "scheduling_type": "priority_speech",
        "decision_eligible": True,
        "priority_speech_aggregated": len(fragments) > 1,
        "priority_speech_fragment_count": len(fragments),
        "priority_speech_rejected_final_count": interaction.rejected_final_count,
        "asr_fragments": fragments,
    })
    metadata.pop("suppress_decision", None)
    return replace(
        last,
        start_timestamp_ms=first.start_timestamp_ms,
        text="\n".join(fragment["text"] for fragment in fragments),
        audio=_combined_audio(signals),
        metadata=metadata,
    )


def _combined_audio(signals: tuple[AsrSignal, ...]) -> AudioBufferRef | None:
    audio_refs = tuple(signal.audio for signal in signals if signal.audio is not None)
    if not audio_refs:
        return None
    first = audio_refs[0]
    return AudioBufferRef(
        (chunk for audio in audio_refs for chunk in audio.chunks),
        sample_rate=first.sample_rate,
        channels=first.channels,
        sample_width=first.sample_width,
        start_timestamp_ms=audio_refs[0].start_timestamp_ms,
        end_timestamp_ms=audio_refs[-1].end_timestamp_ms,
    )
