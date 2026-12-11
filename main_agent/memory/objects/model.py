# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Current object memories with source-bound, throttled visual observations."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from uuid import UUID


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _timestamp(value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("timestamp_ms must be a positive integer")
    return value


@dataclass(frozen=True)
class ObjectMemoryRecord:
    id: str
    category: str
    description: str
    location_text: str | None
    image_refs: list[str]
    owner_subject_id: str | None
    timestamp_ms: int
    source: dict[str, Any]
    owner_name: str | None = None
    first_seen_at_ms: int | None = None
    last_seen_at_ms: int | None = None
    last_observation: dict[str, Any] | None = None
    revision: int = 1
    last_mutation_id: str = ""

    def __post_init__(self):
        if (self.source.get("kind") == "visual" and self.first_seen_at_ms is None
                and self.last_seen_at_ms is None and self.last_observation is None):
            object.__setattr__(self, "first_seen_at_ms", self.timestamp_ms)
            object.__setattr__(self, "last_seen_at_ms", self.timestamp_ms)
            object.__setattr__(self, "last_observation", {
                "image_ref": self.image_refs[0] if self.image_refs else "",
                **{key: self.source.get(key, "") for key in ("frame_id", "session_id", "source_id")},
                "capture_location": self.source.get("capture_location"),
            })

    @classmethod
    def parse(cls, value: dict) -> ObjectMemoryRecord:
        if not isinstance(value, dict):
            raise ValueError("object record fields do not match the schema")
        row = {"owner_name": None, "first_seen_at_ms": None, "last_seen_at_ms": None,
               "last_observation": None, "revision": 1, "last_mutation_id": "", **value}
        if set(row) != set(cls.__dataclass_fields__):
            raise ValueError("object record fields do not match the schema")
        row["id"] = str(UUID(_text(row["id"], "id")))
        for name in ("category", "description"):
            row[name] = _text(row[name], name)
        for name in ("location_text", "owner_subject_id", "owner_name"):
            if row[name] is not None:
                row[name] = _text(row[name], name)
        owner = row["owner_subject_id"]
        if owner is not None and not owner.startswith(("subject_", "sub_")):
            raise ValueError("owner must be a canonical subject ID")
        row["timestamp_ms"] = _timestamp(row["timestamp_ms"])
        refs = row["image_refs"]
        if not isinstance(refs, list) or len(refs) > 1:
            raise ValueError("a record has at most one supporting image")
        for ref in refs:
            _text(ref, "image_ref")
            if any(token in ref for token in ("/", "\\", "..")):
                raise ValueError("image_ref must be an opaque media key")
        source = row["source"]
        required = {"kind", "session_id", "source_id", "frame_id", "input_id", "input_text"}
        if not isinstance(source, dict) or not required <= set(source) or set(source) - required - {"ownership", "capture_location"}:
            raise ValueError("invalid source fields")
        if source["kind"] not in {"visual", "user_statement"}:
            raise ValueError("invalid source kind")
        for name in required - {"kind"}:
            if not isinstance(source[name], str):
                raise ValueError(f"source.{name} must be a string")
        _text(source["session_id"], "session_id")
        if source["kind"] == "visual" and (len(refs) != 1 or not source["frame_id"]):
            raise ValueError("visual records require an anchored image and frame ID")
        if source["kind"] == "user_statement" and (not source["input_id"] or not source["input_text"]):
            raise ValueError("statements require the original input")
        ownership = source.get("ownership")
        if owner is not None or row["owner_name"] is not None:
            if not isinstance(ownership, dict) or set(ownership) != {"input_id", "input_text", "timestamp_ms"}:
                raise ValueError("ownership requires a user declaration")
            _text(ownership["input_id"], "ownership.input_id")
            _text(ownership["input_text"], "ownership.input_text")
            _timestamp(ownership["timestamp_ms"])
        elif ownership is not None:
            raise ValueError("ownership source requires an owner")
        if "capture_location" in source:
            location = source["capture_location"]
            if not isinstance(location, dict) or location.get("valid") is not True:
                raise ValueError("capture_location must be valid source metadata")
        if type(row["revision"]) is not int or row["revision"] < 1:
            raise ValueError("revision must be positive")
        if not isinstance(row["last_mutation_id"], str):
            raise ValueError("invalid mutation ID")
        row = asdict(cls(**row))
        first, last, observation = (row[key] for key in ("first_seen_at_ms", "last_seen_at_ms", "last_observation"))
        if any(value is not None for value in (first, last, observation)):
            if type(first) is not int or type(last) is not int or not 0 < first <= last:
                raise ValueError("invalid visual observation times")
            required_observation = {"image_ref", "frame_id", "session_id", "source_id", "capture_location"}
            if not isinstance(observation, dict) or set(observation) != required_observation:
                raise ValueError("invalid last observation")
            for key in ("image_ref", "frame_id", "session_id"):
                _text(observation[key], key)
            if not isinstance(observation["source_id"], str):
                raise ValueError("invalid observation source")
            if any(token in observation["image_ref"] for token in ("/", "\\", "..")):
                raise ValueError("invalid observation image reference")
            location = observation["capture_location"]
            if location is not None and (not isinstance(location, dict) or location.get("valid") is not True):
                raise ValueError("invalid observation position")
        # Copy nested caller-owned containers at the boundary.
        return cls(**asdict(cls(**row)))

    def to_dict(self) -> dict:
        return asdict(self)


def snapshot_time(record):
    row = record.to_dict() if isinstance(record, ObjectMemoryRecord) else record
    return max(row["timestamp_ms"], row.get("last_seen_at_ms") or 0)


def observation_location(record):
    row = record.to_dict() if isinstance(record, ObjectMemoryRecord) else record
    return (row.get("last_observation") or {}).get("capture_location") or {}
