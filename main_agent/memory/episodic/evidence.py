# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
from dataclasses import dataclass
from typing import Any

from main_agent.memory.storage.frames import FrameStore, FrameWrite
from main_agent.memory.people.keys import is_memory_person_key, reliable_face
from main_agent.memory.models import format_time_millis_text
from main_agent.memory.people.observations import collect_person_observations
from main_agent.memory.episodic.lifecycle import frame_keys

from main_agent.runtime.content.memory.timeline import RuntimeEvent, RuntimeSegment
from main_agent.runtime.content.memory.projection import USER_EVENT_KINDS, project_timeline
from main_agent.perception.visual_images import frame_image


@dataclass(frozen=True)
class SegmentEvidence:
    """Code-owned, lossless evidence handed from Runtime to MemoryBackend."""

    event_ids: tuple[str, ...]
    event_timeline: tuple[dict[str, Any], ...]
    dialogue: tuple[dict[str, Any], ...]
    people: tuple[str, ...]
    boundary_candidates_ms: tuple[int, ...]
    media_id: str
    frames: tuple[dict[str, Any], ...]
    identity_observations: tuple[dict[str, Any], ...] = ()
    person_observations: tuple[dict[str, Any], ...] = ()

    def refs(self) -> dict[str, Any]:
        return {
            "event_ids": list(self.event_ids),
            "event_timeline": [dict(item) for item in self.event_timeline],
            "source_frame_refs": [str(item[key]) for item in self.event_timeline if item.get("kind") == "frame"
                                  for key in ("ref", "capture_ref") if item.get(key)],
            "dialogue": [dict(item) for item in self.dialogue],
            "people": list(self.people),
            "boundary_candidates_ms": list(self.boundary_candidates_ms),
            "media_id": self.media_id,
            "frames": [dict(item) for item in self.frames],
            "identity_observations": [dict(item) for item in self.identity_observations],
            "person_observations": [dict(item) for item in self.person_observations],
        }


async def build_segment_evidence(
    segment: RuntimeSegment,
    frame_store: FrameStore,
) -> SegmentEvidence:
    frame_refs, writes = await asyncio.to_thread(_frame_writes, segment)
    if writes:
        try:
            await frame_store.put_many(writes)
        except Exception:
            frame_refs = []
    events = tuple(sorted(segment.events, key=lambda item: int(item.timestamp_ms or 0)))
    return SegmentEvidence(
        event_ids=tuple(event.id for event in events),
        event_timeline=tuple({
            "event_id": event.id,
            "ref": event.ref,
            "capture_ref": next((key for key in frame_keys("", event.session_id, event.data.get("metadata") or {}) if key), ""),
            "kind": event.kind,
            "ts_ms": int(event.timestamp_ms or 0),
        } for event in events),
        dialogue=tuple(_dialogue(segment, events)),
        people=tuple(_people(events)),
        boundary_candidates_ms=tuple(sorted({
            int(event.timestamp_ms)
            for event in events
            if int(segment.start_ms or 0) < int(event.timestamp_ms or 0) < int(segment.end_ms or 0)
        })),
        media_id=_media_id(segment, events),
        frames=tuple(frame_refs),
        identity_observations=tuple(_identity_observations(events)),
        person_observations=tuple(collect_person_observations(events, session_id=segment.session_id)),
    )


def minimal_evidence(segment: RuntimeSegment) -> SegmentEvidence:
    events = tuple(sorted(segment.events, key=lambda item: int(item.timestamp_ms or 0)))
    return SegmentEvidence(
        event_ids=tuple(event.id for event in events),
        event_timeline=tuple({
            "event_id": event.id,
            "ref": event.ref,
            "capture_ref": next((key for key in frame_keys("", event.session_id, event.data.get("metadata") or {}) if key), ""),
            "kind": event.kind,
            "ts_ms": int(event.timestamp_ms or 0),
        } for event in events),
        dialogue=tuple(_dialogue(segment, events)),
        people=tuple(_people(events)),
        boundary_candidates_ms=tuple(sorted({
            int(event.timestamp_ms)
            for event in events
            if int(segment.start_ms or 0) < int(event.timestamp_ms or 0) < int(segment.end_ms or 0)
        })),
        media_id=_media_id(segment, events),
        frames=(),
        identity_observations=tuple(_identity_observations(events)),
        person_observations=tuple(collect_person_observations(events, session_id=segment.session_id)),
    )


def _identity_observations(events: tuple[RuntimeEvent, ...]) -> list[dict[str, Any]]:
    """Keep only confirmed FaceIdentity observations for subject assignment."""
    observations: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        data = event.data if isinstance(event.data, dict) else {}
        if event.kind == "frame":
            frame = data.get("frame")
            faces = frame.get("faces") if isinstance(frame, dict) else getattr(frame, "faces", None)
        elif event.kind in {"speech_final", "text"}:
            metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
            attribution = _attribution(data, metadata)
            faces = (attribution,) if attribution.get("visibility") == "visible" else ()
        else:
            continue
        for face in faces or ():
            person_id = str(_get(face, "person_id") or "").strip()
            store_id = str(_get(face, "identity_store_id") or "").strip()
            if (
                not person_id or not store_id
                or str(_get(face, "identity_status") or "") != "confirmed"
            ):
                continue
            key = (store_id, person_id)
            revision = int(_get(face, "identity_revision") or 0)
            if key in observations and observations[key]["identity_revision"] >= revision:
                continue
            observations[key] = {
                "person_id": person_id,
                "identity_store_id": store_id,
                "identity_revision": revision,
            }
    return list(observations.values())


def _dialogue(
    segment: RuntimeSegment,
    events: tuple[RuntimeEvent, ...],
) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for event in project_timeline(events, audience="dialogue"):
        data = event.data if isinstance(event.data, dict) else {}
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        text = ""
        speaker = ""
        source = ""
        playback_status = "not_applicable"
        attribution: dict[str, Any] = {}
        fragments: list[Any] = []
        if event.kind in USER_EVENT_KINDS:
            text = str(
                metadata.get("raw_transcript")
                or data.get("raw_transcript")
                or data.get("text")
                or ""
            ).strip()
            attribution = _attribution(data, metadata)
            speaker = _speaker(data, metadata, attribution)
            fragments = list(data.get("asr_fragments") or metadata.get("asr_fragments") or ())
            source = "asr"
        elif event.kind == "tool_completed" and str(data.get("tool_name") or "") == "speak":
            arguments = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
            text = str(arguments.get("text") or data.get("text") or "").strip()
            speaker = "agent_self"
            source = "agent_decision"
            playback_status = "completed"
        if not text:
            continue
        turns.append({
            "event_id": event.id,
            "session_id": segment.session_id,
            "chunk_id": segment.id,
            "ts_ms": int(event.timestamp_ms or 0),
            "timestamp": format_time_millis_text(int(event.timestamp_ms or 0)),
            "speaker": speaker or "unknown_speaker",
            "text": text,
            "source": source,
            "speaker_attribution": attribution,
            "asr_fragments": fragments,
            "playback_status": playback_status,
        })
    return turns


def _people(events: tuple[RuntimeEvent, ...]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for event in events:
        data = event.data if isinstance(event.data, dict) else {}
        if event.kind == "frame":
            frame = data.get("frame")
            faces = frame.get("faces") if isinstance(frame, dict) else getattr(frame, "faces", None)
            for face in faces or ():
                if reliable_face(face):
                    _add_person(result, seen, _get(face, "person_id"))
        if event.kind in {"speech_final", "text"}:
            metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
            attribution = _attribution(data, metadata)
            for source in (data, metadata, attribution):
                _add_person(result, seen, source.get("person_id"))
                _add_person(result, seen, source.get("speaker_id"))
                _add_person(result, seen, source.get("addressed_person_id"))
            evidence = attribution.get("evidence")
            if isinstance(evidence, dict):
                _add_person(result, seen, evidence.get("addressed_person_id"))
    return result


def _add_person(result: list[str], seen: set[str], value: Any) -> None:
    person_id = str(value or "").strip()
    if person_id != "agent_self" and not is_memory_person_key(person_id):
        return
    if person_id in seen:
        return
    seen.add(person_id)
    result.append(person_id)


def _attribution(data: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    value = data.get("speaker_attribution")
    if not isinstance(value, dict):
        value = metadata.get("speaker_attribution")
    return dict(value) if isinstance(value, dict) else {}


def _speaker(
    data: dict[str, Any],
    metadata: dict[str, Any],
    attribution: dict[str, Any],
) -> str:
    for source in (data, metadata, attribution):
        value = str(
            source.get("person_id")
            or source.get("speaker_id")
            or source.get("audio_speaker_id")
            or ""
        ).strip()
        if value:
            return value
    return "unknown_speaker"


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def _media_id(segment: RuntimeSegment, events: tuple[RuntimeEvent, ...]) -> str:
    for event in events:
        data = event.data if isinstance(event.data, dict) else {}
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        value = str(metadata.get("source_id") or data.get("source_id") or "").strip()
        if value:
            return value
    return segment.session_id


def _frame_writes(segment: RuntimeSegment) -> tuple[list[dict[str, Any]], list[FrameWrite]]:
    refs: list[dict[str, Any]] = []
    writes: list[FrameWrite] = []
    for event in segment.events:
        if event.kind != "frame":
            continue
        data = event.data if isinstance(event.data, dict) else {}
        frame = data.get("frame")
        raw = frame_image(frame, variant="raw")
        image, content_type = _decode_image(raw.url)
        if not image:
            continue
        image_uuid = raw.uuid
        token = f"{segment.id}|{event.id}|{event.timestamp_ms}|{image_uuid or event.ref}"
        frame_id = "frame_" + hashlib.sha1(token.encode("utf-8")).hexdigest()[:16]
        writes.append(FrameWrite(
            frame_id=frame_id,
            chunk_id=segment.id,
            session_id=segment.session_id,
            ts_ms=int(event.timestamp_ms or 0),
            content_type=content_type,
            data=image,
        ))
        refs.append({"id": frame_id, "ts_ms": int(event.timestamp_ms or 0), "source_ref": event.ref,
                     "capture_ref": next(iter(frame_keys("", event.session_id, data.get("metadata") or {})), ""),
                     "image_ref": frame_id, "image_variant": "raw"})
    return refs, writes


def _decode_image(data_url: str) -> tuple[bytes, str]:
    prefix, separator, payload = data_url.partition(",")
    if not separator or not prefix.lower().startswith("data:image/"):
        return b"", "image/jpeg"
    content_type = prefix[5:].split(";", 1)[0].lower() or "image/jpeg"
    try:
        return base64.b64decode(payload, validate=False), content_type
    except (binascii.Error, ValueError):
        return b"", content_type
