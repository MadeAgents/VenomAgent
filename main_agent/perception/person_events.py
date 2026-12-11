# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Camera-local encounters, independent of recognition generations and pixels."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Any
from uuid import uuid4


PERSON_EVENT_TYPES = frozenset({
    "face_appeared", "face_identity_candidate", "face_identity_confirmed",
})


def identity_key(face: dict[str, Any]) -> str:
    person = str(face.get("person_id") or "")
    if not person:
        return ""
    return f"{face.get('identity_store_id') or 'local'}:{person}"


def person_event_fact(event: dict[str, Any]) -> str:
    name = str(event.get("display_name") or "").strip()
    kind = event.get("type")
    first = bool(event.get("appeared"))
    subject = "首次检测到这位人物" if first else "刚才已出现的这位人物"
    if kind == "face_identity_candidate" and name:
        return f"{subject}，疑似{name}，身份尚未确认"
    if kind == "face_identity_confirmed" and name:
        suffix = "" if first else "，这是身份更新"
        return f"{subject}，身份现已确认为{name}{suffix}"
    return f"{subject}，身份未知"


@dataclass
class _Encounter:
    id: str = field(default_factory=lambda: uuid4().hex)
    face: dict[str, Any] = field(default_factory=dict)
    first_seen: int = 0
    last_seen: int = 0
    last_capture: int = -1
    hits: int = 0
    appeared: bool = False
    emitted: set[tuple[str, str]] = field(default_factory=set)


@dataclass
class _Source:
    encounters: list[_Encounter] = field(default_factory=list)
    timestamp: int = -1
    clock: int = 0
    available: bool = False


class PersonEventTracker:
    def __init__(self, *, enter_ms: int = 250, exit_ms: int = 2000,
                 relink_ms: int = 1000) -> None:
        self.enter_ms, self.exit_ms, self.relink_ms = enter_ms, exit_ms, relink_ms
        self._sources: dict[str, _Source] = {}

    def clear(self) -> None:
        self._sources.clear()

    def observe(self, source_id: str, timestamp_ms: int,
                annotation: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
        state = self._sources.setdefault(source_id, _Source())
        if timestamp_ms < state.timestamp:
            return [], {}, []
        face_status = str(annotation.get("face_status") or "fresh")
        available = face_status != "unavailable"
        delta = timestamp_ms - state.timestamp
        # Neither an outage nor a gap without observations proves absence.
        if available and state.available and 0 <= delta <= 1000:
            state.clock += delta
        state.timestamp, state.available = timestamp_ms, available
        ended = [e.id for e in state.encounters if available and state.clock - e.last_seen >= self.exit_ms]
        state.encounters[:] = [e for e in state.encounters if e.id not in ended]
        fresh = [dict(f) for f in (annotation.get("faces") or ()) if isinstance(f, dict)
                 and available and face_status != "tracked" and str(f.get("face_status") or "fresh") == "fresh"
                 and not f.get("annotation_age_ms")]
        matched: dict[int, _Encounter] = {}
        used: set[str] = set()

        # Resolve retained tracks before spatial matching, so a new neighbour
        # cannot steal the encounter of a person still detected in this frame.
        for i, face in enumerate(fresh):
            track = _track_key(face)
            candidates = [e for e in state.encounters if e.id not in used
                          and track and track == _track_key(e.face)
                          and (face.get("track_generation") == e.face.get("track_generation")
                               or _distance(e.face, face) <= 2.0)
                          and not _contradicts(e.face, face)]
            if len(candidates) == 1:
                matched[i] = candidates[0]
                used.add(candidates[0].id)
        for i, face in enumerate(fresh):
            if i in matched:
                continue
            key = identity_key(face) if face.get("identity_status") == "confirmed" else ""
            candidates = [e for e in state.encounters if e.id not in used and key
                          and e.face.get("identity_status") == "confirmed" and identity_key(e.face) == key]
            if len(candidates) == 1:
                matched[i] = candidates[0]
                used.add(candidates[0].id)
        for i, face in enumerate(fresh):
            if i in matched:
                continue
            candidates = sorted(((_distance(e.face, face), e) for e in state.encounters
                                 if e.id not in used and state.clock - e.last_seen <= self.relink_ms
                                 and not _contradicts(e.face, face)), key=lambda item: item[0])
            if candidates and candidates[0][0] <= 2.0 and (
                    len(candidates) == 1 or candidates[1][0] - candidates[0][0] >= 0.35) and not any(
                    j != i and j not in matched and _distance(candidates[0][1].face, other) < candidates[0][0] + 0.35
                    for j, other in enumerate(fresh)):
                encounter = candidates[0][1]
            else:
                encounter = _Encounter(first_seen=state.clock, last_seen=state.clock)
                state.encounters.append(encounter)
            matched[i] = encounter
            used.add(encounter.id)

        events, visible = [], []
        for i, face in enumerate(fresh):
            encounter = matched[i]
            if timestamp_ms != encounter.last_capture:
                encounter.hits += 1
            encounter.last_capture, encounter.last_seen = timestamp_ms, state.clock
            encounter.face = face
            visible.append({**face, "encounter_id": encounter.id, "source_id": source_id,
                            "visibility": "visible", "last_seen_timestamp_ms": timestamp_ms,
                            "last_seen_age_ms": 0})
            if encounter.hits < 2 or state.clock - encounter.first_seen < self.enter_ms:
                continue
            key, status = identity_key(face), str(face.get("identity_status") or "unknown")
            stage = status if key and status in {"candidate", "confirmed"} else "appeared"
            first = not encounter.appeared
            encounter.appeared = True
            token = (stage, key if stage != "appeared" else "")
            if not first and (stage == "appeared" or token in encounter.emitted
                              or (stage == "candidate" and ("confirmed", key) in encounter.emitted)):
                continue
            encounter.emitted.add(token)
            kind = "face_appeared" if stage == "appeared" else f"face_identity_{stage}"
            events.append({
                "id": f"person:{source_id}:{encounter.id}:{stage}:{token[1]}",
                "type": kind, "encounter_id": encounter.id, "source_id": source_id,
                "timestamp_ms": timestamp_ms, "identity_status": status if key else "unknown",
                "person_id": str(face.get("person_id") or ""),
                "identity_store_id": str(face.get("identity_store_id") or ""),
                "display_name": str(face.get("display_name") or ""),
                "track_id": face.get("track_id"), "track_generation": face.get("track_generation", ""),
                "bbox": face.get("bbox", []), "appeared": first,
            })
        # Bound provisional false detections as well as stable encounters.
        state.encounters[:] = sorted(state.encounters, key=lambda e: (e.id in used, e.last_seen))[-128:]
        # A tracker hold or one empty frame is not a confirmed departure.
        # Retain the last real observation, explicitly labelled as recent.
        visible.extend({**e.face, "encounter_id": e.id, "source_id": source_id,
                        "visibility": "recent", "last_seen_timestamp_ms": e.last_capture,
                        "last_seen_age_ms": max(0, timestamp_ms - e.last_capture)}
                       for e in state.encounters if e.id not in used and e.appeared)
        return events, {"source_id": source_id, "timestamp_ms": timestamp_ms,
                        "available": available, "faces": visible}, ended


def _contradicts(old: dict[str, Any], new: dict[str, Any]) -> bool:
    return bool(old.get("identity_status") == new.get("identity_status") == "confirmed"
                and identity_key(old) and identity_key(new) and identity_key(old) != identity_key(new))


def _track_key(face: dict[str, Any]) -> str:
    value = face.get("track_id")
    return "" if value is None else str(value)


def _distance(old: dict[str, Any], new: dict[str, Any]) -> float:
    a, b = old.get("bbox", ()), new.get("bbox", ())
    if len(a) != 4 or len(b) != 4:
        return float("inf")
    aw, ah, bw, bh = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    if min(aw, ah, bw, bh) <= 0 or max(aw / bw, bw / aw, ah / bh, bh / ah) > 2.5:
        return float("inf")
    return hypot((a[0] + a[2] - b[0] - b[2]) / 2,
                 (a[1] + a[3] - b[1] - b[3]) / 2) / max(hypot(aw, ah), hypot(bw, bh))
