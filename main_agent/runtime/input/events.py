# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Project accepted perception facts into the public semantic event catalog."""
from __future__ import annotations

from main_agent.contracts import BrainInput
from main_agent.runtime.content.memory.timeline import RuntimeEvent

PERSON_EVENTS = {
    "face_appeared": "visual.person.appeared",
    "face_identity_candidate": "visual.person.identity_candidate",
    "face_identity_confirmed": "visual.person.identity_confirmed",
}


def input_events(source: BrainInput) -> tuple[tuple[str, RuntimeEvent], ...]:
    metadata = dict(source.metadata)
    base = {"metadata": metadata}
    if source.text is not None:
        base["text"] = str(source.text.value)
    if source.image is not None:
        base["frame_ref"] = source.image.id
    if source.trigger == "frame":
        rows = []
        for person in metadata.get("person_events") or ():
            topic = PERSON_EVENTS.get(person.get("type"))
            if topic is None:
                continue
            event_id = str(person.get("id") or source.input_id)
            facts = [(topic, event_id)]
            if person.get("appeared") and topic != "visual.person.appeared":
                facts.insert(0, ("visual.person.appeared", event_id + ":appeared"))
            for name, identifier in facts:
                rows.append((name, RuntimeEvent(name, source.timestamp_ms, source.session_id,
                    source.input_id, {**base, **person}, id=identifier)))
        if metadata.get("visual_event_text"):
            topic = metadata.get("visual_event_name", "visual.scene_event")
            if topic not in {"visual.user_intent", "visual.scene_event"}:
                topic = "visual.scene_event"
            rows.append((topic, RuntimeEvent(topic, source.timestamp_ms, source.session_id,
                source.input_id, {**base, "text": str(metadata["visual_event_text"])}, id=source.input_id)))
        return tuple(rows)
    if (source.trigger in {"text", "manual", "speech_final"}
            and source.text is not None and str(source.text.value or "").strip()
            and not metadata.get("system_origin")):
        return (("user.input", RuntimeEvent(source.trigger, source.timestamp_ms, source.session_id,
            source.input_id, base, id=source.input_id)),)
    return ()
