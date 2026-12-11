# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import time
import inspect
from dataclasses import replace
from main_agent.contracts import BrainInput
from main_agent.tools import InvocationContext
from main_agent.runtime.content.memory.timeline import RuntimeEvent
from main_agent.runtime.input.events import input_events

from main_agent.runtime.recording import (
    event_from_input, is_decision_frame, now_ms, person_identity_events, visual_frame,
)


class RuntimeInputPipeline:
    """InputPipeline responsibilities composed by AgentRuntime."""

    def accept_audio_sample(self, observation: BrainInput) -> None:
        if self._closed:
            return
        observation = self.audio.append(observation)
        self.content_changed("perception", ref=observation.audio.id, session_id=observation.session_id, persisted=False)

    async def accept_input(self, observation: BrainInput) -> None:
        if self._closed:
            return
        if observation.trigger == "audio":
            self.accept_audio_sample(observation)
            return
        if observation.metadata.get("person_presence_update"):
            self.observations.update_person_presence(observation)
            self.content_changed("perception", session_id=observation.session_id, persisted=False)
            return
        if observation.metadata.get("visual_sample_update"):
            await self.accept_visual_sample(observation)
            return
        self.interaction.note_external_activity(observation)
        if (observation.trigger == "speech_start"
                or observation.metadata.get("activity_kind") == "priority_speech_start"):
            prefetch = getattr(self.views, "prefetch_interaction_memory", None)
            if callable(prefetch):
                prefetch(query={
                    "session_id": observation.session_id, "input_id": observation.input_id,
                    "now_ms": observation.timestamp_ms,
                    "trigger": {"kind": observation.trigger, "ts_ms": observation.timestamp_ms},
                })
        if observation.trigger == "speech_start":
            self.state.observe_input(observation)
            # This posture is optional and must never compete with a new
            # utterance. Cancel only reply-turn tasks, leaving user work alone.
            discard_review = getattr(self.interaction, "discard_speaker_turn_review", None)
            if callable(discard_review):
                discard_review(interrupt_speech=not self._interrupt_on_speech_start)
            for task in self.task_board.snapshot():
                if (task.session_id != observation.session_id or task.purpose != "reply_turn"
                        or task.state not in {"queued", "running"}):
                    continue
                was_running = task.state == "running"
                if was_running:
                    self.control.cancel(InvocationContext(scope="task", task_id=task.id, session_id=task.session_id))
                    if self._on_speaker_turn_interrupted is not None:
                        try:
                            result = self._on_speaker_turn_interrupted(task.session_id)
                            if inspect.isawaitable(result):
                                await result
                        except Exception as exc:
                            self.observability.emit("speaker_turn_stop_failed", data={"error": str(exc)})
                if (current := self.task_board.get(task.id)) is not None and current.state in {"queued", "running"}:
                    await self.task_board.transition(task.id, "cancelled", message="新一轮用户说话，已停止姿态转身")
        audio = observation.metadata.get("audio_event")
        if isinstance(audio, dict) and audio.get("name") == "audio.barge_in":
            event = RuntimeEvent("audio.barge_in", observation.timestamp_ms, observation.session_id,
                str(audio.get("utterance_id") or observation.input_id),
                {**audio, "source_id": observation.metadata.get("capture_source_id", "")})
            self.publish("audio.barge_in", event, record=True)
            await self.handle_audio_event(event)
        original_frames = self._speech_memory_frames.get(observation.session_id, ())
        if (observation.text is not None or observation.trigger == "speech_start") and "source_frame_refs" not in observation.metadata:
            anchor_ms = int(observation.metadata.get("speech_start_timestamp_ms") or observation.timestamp_ms)
            frames = [frame for frame in self.observations.visual_window()
                      if frame.session_id == observation.session_id and frame.timestamp_ms <= anchor_ms
                      and anchor_ms - frame.timestamp_ms <= 10000 and frame.image is not None]
            refs = [str(frame.metadata.get("capture_id") or frame.image.id)
                    for frame in sorted(frames, key=lambda value: value.timestamp_ms)[-1:]]
            previous = self._speech_memory_refs.get(observation.session_id)
            if observation.trigger == "speech_start":
                self._speech_memory_refs[observation.session_id] = (anchor_ms, refs)
            elif previous and abs(previous[0] - anchor_ms) <= 2000:
                refs = previous[1]
            if observation.trigger in {"speech_final", "speech_aborted"}:
                self._speech_memory_refs.pop(observation.session_id, None)
            observation = replace(observation, metadata={**observation.metadata, "source_frame_refs": refs})
        if observation.trigger == "speech_start":
            from main_agent.memory.inputs import freeze_source
            anchor = freeze_source(observation, self.observations.visual_window())
            self._speech_memory_frames[observation.session_id] = anchor.frames
        if observation.text is not None and not observation.source_snapshots:
            from main_agent.memory.inputs import freeze_source
            observation = replace(observation, source_snapshots=(freeze_source(
                observation, original_frames or self.observations.visual_window()),))
        if observation.trigger in {"speech_final", "speech_aborted"}:
            self._speech_memory_frames.pop(observation.session_id, None)
        recovered = False
        if observation.trigger == "frame" and not observation.metadata.get("event_frame_id"):
            received_ms = now_ms()
            observation = replace(observation, metadata={
                **observation.metadata,
                "received_timestamp_ms": int(observation.metadata.get("received_timestamp_ms") or received_ms),
            })
            self._last_visual_frame_at = time.monotonic()
            recovered = self.state.note_visual_frame(received_ms)
        self.state.observe_input(observation)
        # The input enters the timeline before anything can react to it: brains
        # woken by publish (e.g. the fast-path stop round) then append their
        # tool events strictly after the user line that caused them.
        durable = str(observation.metadata.get("retention") or "durable") != "turn"
        event = event_from_input(observation)
        if durable:
            if event is not None:
                self.append_event(event)
            for person_event in person_identity_events(observation):
                self.append_event(person_event)
        # This is non-blocking internally: slow brains cannot backpressure
        # Perception and frame bursts are coalesced.
        routed = observation
        events = input_events(observation)
        allowed = not events
        for topic, source_event in events:
            allowed |= self.interaction.event_allowed(topic, source_event)
        if not allowed:
            routed = replace(observation, metadata={**observation.metadata, "decision_eligible": False})
        await self.observations.publish(routed)
        for topic, source_event in events:
            self.events.publish(topic, source_event)
        self.content_changed("perception", ref=observation.input_id, session_id=observation.session_id, persisted=False)
        if recovered:
            self.report_state(
                key="visual", status="recovered", reason="frame_resumed",
                message="视觉画面已恢复", severity="info", active=False,
            )
        if observation.trigger != "frame" or is_decision_frame(observation):
            self.observability.emit(
                "input_routed",
                session_id=observation.session_id,
                data={
                    "trigger": observation.trigger,
                    "runtime_trigger": str(
                        observation.metadata.get("runtime_trigger")
                        or observation.trigger
                    ),
                    "input_id": observation.input_id,
                    "text": (
                        str(observation.text.value or "").strip()
                        if observation.text is not None
                        else ""
                    ),
                    "frame_ref": observation.image.id if observation.image is not None else "",
                    "task_ids": [task.id for task in self.task_board.running()],
                    "metadata": dict(observation.metadata),
                },
            )
        if durable:
            self._observe_memory(observation)

    async def accept_visual_sample(self, observation: BrainInput) -> None:
        """Accept a continuous visual sample without scheduling a Brain turn."""

        if self._closed:
            return
        if observation.metadata.get("person_presence_update"):
            self.observations.update_person_presence(observation)
            self.content_changed("perception", session_id=observation.session_id, persisted=False)
            return
        if observation.trigger != "frame" or observation.image is None:
            raise ValueError("visual sample must be a frame input with image")
        if observation.metadata.get("visual_sample_update"):
            self._accept_visual_annotation(observation)
            return
        received_ms = now_ms()
        observation = replace(observation, metadata={
            **observation.metadata,
            "received_timestamp_ms": int(observation.metadata.get("received_timestamp_ms") or received_ms),
        })
        self._last_visual_frame_at = time.monotonic()
        recovered = self.state.note_visual_frame(received_ms)
        self.state.observe_input(observation)
        durable = str(observation.metadata.get("retention") or "durable") != "turn"
        if durable:
            self.append_event(RuntimeEvent(
                kind="frame",
                timestamp_ms=observation.timestamp_ms,
                session_id=observation.session_id,
                ref=observation.image.id,
                data={
                    "metadata": dict(observation.metadata),
                    "frame": visual_frame(observation),
                },
            ))
        await self.observations.publish_visual_sample(observation)
        if self.visual_brain is not None:
            self.visual_brain.offer(observation)
        else:
            self._visual_disabled_samples += 1
        self.content_changed("perception", ref=observation.image.id, session_id=observation.session_id, persisted=False)
        if recovered:
            self.report_state(
                key="visual", status="recovered", reason="frame_resumed",
                message="视觉画面已恢复", severity="info", active=False,
            )
        if durable:
            self._observe_memory(observation)

    def _observe_memory(self, observation: BrainInput, *, annotation: bool = False) -> None:
        owners = self.owner_subscriptions
        if owners is not None:
            owners.observe_input(observation, self.observations.visual_window(), annotation=annotation)

    def _accept_visual_annotation(self, observation: BrainInput) -> None:
        capture_id = str(observation.metadata.get("capture_id") or "")
        source_id = str(observation.metadata.get("capture_source_id") or "")
        original = self.timeline.capture_event(
            session_id=observation.session_id, source_id=source_id, capture_id=capture_id,
        )
        cached = next((item for item in reversed((
            *self.observations.retained_visuals(), *self.observations.visual_window()))
            if item.session_id == observation.session_id
            and str(item.metadata.get("capture_source_id") or "") == source_id
            and (str(item.metadata.get("capture_id") or "") == capture_id if capture_id
                 else item.image is not None and item.image.id == observation.image.id)), None)
        previous = original.data.get("frame") if original is not None else visual_frame(cached) if cached else None
        annotation = visual_frame(observation)
        if previous is None or annotation is None or annotation.source_ts != previous.source_ts:
            return
        # Only annotations may change. The capture's pixels, clock and location
        # remain those admitted with the original sample, even after eviction.
        frame = previous.model_copy(update={key: getattr(annotation, key) for key in (
            "faces", "face_status", "annotation_age_ms", "annotation_version",
            "annotated_image_data_url", "annotated_image_uuid",
        )})
        metadata = original.data["metadata"] if original is not None else cached.metadata
        image = cached.image if cached is not None else observation.image
        observation = replace(observation, timestamp_ms=previous.source_ts,
            image=replace(observation.image, id=previous.image_uuid,
                timestamp_ms=previous.source_ts, metadata=image.metadata,
                value={**image.value, **frame.model_dump(mode="python")}),
            metadata={**metadata, "visual_sample_update": True})
        self.observations.update_visual_sample(observation)
        self.content_changed("perception", ref=previous.image_uuid, session_id=observation.session_id,
                             revision=frame.annotation_version, persisted=False)
        if original is not None and self.timeline.annotate_active_frame(original, frame):
            return
        if str(metadata.get("retention") or "durable") != "turn":
            self._observe_memory(observation, annotation=True)
