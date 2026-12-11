# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

from main_agent.runtime.content.memory.timeline import RuntimeEvent, RuntimeSegment
from main_agent.memory.models import IdentityMemory
from utils.serialization import to_jsonable


class MemorySpool:
    """Small crash-safe journal for Memory work not yet durably acknowledged."""

    def __init__(self, path: str | Path | None) -> None:
        self._path = Path(path) if path is not None else None
        self._segments: dict[str, dict[str, Any]] = {}
        self._identities: dict[str, dict[str, Any]] = {}
        self._load()

    def recovered_segments(self) -> tuple[RuntimeSegment, ...]:
        result: list[RuntimeSegment] = []
        for payload in self._segments.values():
            try:
                if "spool_file" in payload:
                    payload = json.loads(self._segment_path(payload["spool_file"]).read_text(encoding="utf-8"))
                result.append(_segment_from_dict(payload))
            except Exception:
                continue
        # JSON keys are sorted on disk; random segment ids are not event order.
        return tuple(sorted(result, key=lambda item: (
            item.start_ms, item.end_ms, item.session_id, item.id,
        )))

    def recovered_identities(self) -> tuple[tuple[str, IdentityMemory, str], ...]:
        result: list[tuple[str, IdentityMemory, str]] = []
        for person_id, stored in self._identities.items():
            try:
                if isinstance(stored.get("identity"), dict):
                    payload = dict(stored["identity"])
                    submission_id = str(stored.get("submission_id") or "")
                else:
                    # Backward compatibility with v1 spool rows.
                    payload = stored
                    submission_id = ""
                result.append((person_id, IdentityMemory(**payload), submission_id))
            except Exception:
                continue
        return tuple(result)

    def discard_pending_segments(self) -> int:
        """Drop the previous run's summary backlog without decoding evidence files."""
        previous = self._segments
        if not previous:
            return 0
        self._segments = {}
        if self._path is not None and not self._flush():
            self._segments = previous
            raise OSError("Failed to discard previous summary backlog")
        for stored in previous.values():
            if "spool_file" in stored:
                try:
                    self._segment_path(stored["spool_file"]).unlink(missing_ok=True)
                except (OSError, ValueError):
                    pass  # Unreferenced files cannot be replayed.
        return len(previous)

    def put_segment(self, segment: RuntimeSegment) -> bool:
        payload = _segment_to_dict(segment)
        if self._path is None:
            self._segments[segment.id] = payload
            return False
        # Images belong in immutable per-segment files. The small manifest can
        # change without serializing every pending segment's base64 again.
        name = sha256(segment.id.encode("utf-8")).hexdigest() + ".json"
        try:
            path = self._segment_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(temporary, path)
        except Exception:
            self._segments[segment.id] = payload
            return False
        self._segments[segment.id] = {"spool_file": name}
        return self._flush()

    def share_segment(self, source: "MemorySpool", segment: RuntimeSegment) -> bool:
        """Retain the same immutable evidence file for an independent consumer.

        A hard link gives each consumer its own acknowledgement lifetime without
        serializing/copying the photos again. Legacy/in-memory spools retain the
        existing put_segment fallback when no durable source file is available.
        """
        stored = source._segments.get(segment.id, {})
        if self._path is None or "spool_file" not in stored:
            return self.put_segment(segment)
        name = stored["spool_file"]
        try:
            target = self._segment_path(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.link(source._segment_path(name), target)
            self._segments[segment.id] = {"spool_file": name}
            return self._flush()
        except OSError:
            # Different filesystems may not support links. Durability matters
            # more than the optimization; use the existing journal operation.
            return self.put_segment(segment)

    def complete_segment(self, segment_id: str) -> None:
        key = str(segment_id or "")
        stored = self._segments.pop(key, None)
        if stored is not None:
            if not self._flush() and self._path is not None:
                self._segments[key] = stored
                raise OSError("Failed to acknowledge segment spool")
            if "spool_file" in stored:
                # A committed manifest no longer references this exact file.
                try:
                    self._segment_path(stored["spool_file"]).unlink(missing_ok=True)
                except OSError:
                    pass  # harmless orphan, never replayed

    def _segment_path(self, name: str) -> Path:
        if (self._path is None or len(name) != 69 or not name.endswith(".json")
                or any(char not in "0123456789abcdef" for char in name[:-5])):
            raise ValueError("Invalid segment spool filename")
        return self._path.with_name(self._path.name + ".segments") / name

    def put_identity(
        self,
        person_id: str,
        identity: Any,
        *,
        submission_id: str = "",
    ) -> bool:
        allowed = _identity_payload(identity)
        if allowed is None:
            return False
        self._identities[str(person_id)] = {
            "identity": allowed,
            "submission_id": str(submission_id or ""),
        }
        return self._flush()

    def complete_identity(self, person_id: str, identity: Any) -> None:
        key = str(person_id or "")
        expected = _identity_payload(identity)
        stored = self._identities.get(key)
        payload = stored.get("identity") if isinstance(stored, dict) else None
        if payload is None:
            payload = stored
        if expected is not None and payload == expected:
            self._identities.pop(key, None)
            self._flush()

    def revoke_identity_submission(self, *, session_id: str, speech_event_id: str) -> None:
        prefix = f"{str(session_id or 'default')}:{str(speech_event_id or '')}:"
        removed = False
        for person_id, stored in tuple(self._identities.items()):
            submission_id = (
                str(stored.get("submission_id") or "")
                if isinstance(stored, dict)
                else ""
            )
            if submission_id and submission_id.startswith(prefix):
                self._identities.pop(person_id, None)
                removed = True
        if removed:
            self._flush()

    def snapshot(self) -> dict[str, int | bool]:
        return {
            "enabled": self._path is not None,
            "pending_segments": len(self._segments),
            "pending_identities": len(self._identities),
        }

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            value = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(value, dict):
            return
        segments = value.get("segments")
        identities = value.get("identities")
        if isinstance(segments, dict):
            self._segments = {
                str(key): dict(payload)
                for key, payload in segments.items()
                if isinstance(payload, dict)
            }
        if isinstance(identities, dict):
            self._identities = {
                str(key): dict(payload)
                for key, payload in identities.items()
                if isinstance(payload, dict)
            }

    def _flush(self) -> bool:
        if self._path is None:
            return False
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._path.with_name(self._path.name + ".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "segments": self._segments,
                        "identities": self._identities,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            os.replace(temporary, self._path)
            return True
        except Exception:
            return False


def _segment_to_dict(segment: RuntimeSegment) -> dict[str, Any]:
    return {
        "id": segment.id,
        "session_id": segment.session_id,
        "start_ms": segment.start_ms,
        "end_ms": segment.end_ms,
        "events": [
            {
                "id": event.id,
                "kind": event.kind,
                "timestamp_ms": event.timestamp_ms,
                "session_id": event.session_id,
                "ref": event.ref,
                "data": to_jsonable(event.data),
            }
            for event in segment.events
        ],
    }


def _identity_payload(identity: Any) -> dict[str, Any] | None:
    payload = to_jsonable(identity)
    if not isinstance(payload, dict):
        return None
    allowed = {
        key: payload.get(key)
        for key in (
            "name",
            "description",
            "confidence",
            "formed_at_ms",
        )
        if key in payload
    }
    try:
        IdentityMemory(**allowed)
    except Exception:
        return None
    return allowed


def _segment_from_dict(payload: dict[str, Any]) -> RuntimeSegment:
    events = tuple(
        RuntimeEvent(
            id=str(event.get("id") or ""),
            kind=str(event.get("kind") or ""),
            timestamp_ms=int(event.get("timestamp_ms") or 0),
            session_id=str(event.get("session_id") or "default"),
            ref=str(event.get("ref") or ""),
            data=dict(event.get("data") or {}),
        )
        for event in payload.get("events") or ()
        if isinstance(event, dict)
    )
    return RuntimeSegment(
        id=str(payload.get("id") or ""),
        session_id=str(payload.get("session_id") or "default"),
        start_ms=int(payload.get("start_ms") or 0),
        end_ms=int(payload.get("end_ms") or 0),
        events=events,
    )
