# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .models import IdentityMemory, MemoryIngestResult, SegmentInput


class MemoryBackendPort(Protocol):
    """The asynchronous backend required by session memory workers."""

    @property
    def object_store(self) -> Any | None: ...

    async def retrieve_for_brain(self, query: dict[str, Any]) -> dict[str, Any]: ...
    async def search_for_brain(self, intent: dict[str, Any]) -> dict[str, Any]: ...
    async def take_note(self, text: str) -> int: ...
    async def ingest_segment_summary(self, summary: SegmentInput) -> MemoryIngestResult | None: ...
    async def read_summary_predecessor(self, payload: dict[str, Any]) -> dict[str, Any] | None: ...
    async def record_person_observations(self, observations: list[dict[str, Any]], *, session_id: str) -> None: ...
    async def ingest_dialogue(self, *, session_id: str, chunk_id: str, dialogue: list[dict[str, Any]]) -> None: ...
    async def read_uncovered_dialogue(self, session_id: str, *, limit: int = 100, now_ms: int = 0) -> list[dict[str, Any]]: ...
    async def read_person_identity(self, person_id: str) -> IdentityMemory | None: ...
    async def upsert_person_identity(self, person_id: str, identity: IdentityMemory) -> bool: ...


class IdentityWriter(Protocol):
    """Durable session writer used by person identity inference."""

    async def read_person_identity(self, person_id: str) -> IdentityMemory | None: ...
    async def upsert_person_identity(self, person_id: str, identity: IdentityMemory, *, submission_id: str = "") -> bool: ...
    def revoke_identity_submission(self, *, session_id: str, speech_event_id: str) -> None: ...


class MemorySearchPort(Protocol):
    """Entity/time search presented to the tool registry."""

    @property
    def timeout_sec(self) -> float: ...

    async def search(self, arguments: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class SharedMemoryView:
    """One audience-neutral memory projection shared by both brains."""

    text: str = ""
    people: dict[str, Any] = field(default_factory=dict)
    identity_map: dict[str, str] = field(default_factory=dict)
    face_identity_map: dict[str, str] | None = None
    facts: tuple[str, ...] = ()
    summaries: tuple[dict[str, Any], ...] = ()
    summary_state: dict[str, Any] = field(default_factory=dict)
    recent_dialogue: tuple[dict[str, Any], ...] = ()
    status: str = "completed"
    error: str = ""
    diagnostic_read_id: str = ""

    def to_prompt_dict(self) -> dict[str, Any]:
        result = {
            "text": self.text,
            "people_context": dict(self.people),
            "identity_map": dict(self.identity_map),
            "general_facts": list(self.facts),
            "recent_chunks": [dict(item) for item in self.summaries],
            "summary_state": dict(self.summary_state),
            "recent_dialogue": [dict(item) for item in self.recent_dialogue],
            "status": self.status,
            "error": self.error,
        }
        if self.face_identity_map is not None:
            result["face_identity_map"] = dict(self.face_identity_map)
        return result
