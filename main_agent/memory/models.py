# Copyright 2026 OPPO
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runtime contracts for segment, fact, and retrieval memory data."""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

_BEIJING_TZ = timezone(timedelta(hours=8))


def now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def format_time_text(ts_ms: int) -> str:
    """Render an epoch millisecond timestamp in Beijing time."""
    if ts_ms <= 0:
        ts_ms = now_ms()
    return datetime.fromtimestamp(ts_ms / 1000, tz=_BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")


def format_time_millis_text(ts_ms: int) -> str:
    """Render a timestamp with milliseconds for deterministic evidence."""
    value = int(ts_ms)
    if value < 0:
        return "未知时间"
    if value < 946_684_800_000:
        return f"t+{value}ms"
    rendered = datetime.fromtimestamp(value / 1000, tz=_BEIJING_TZ)
    return rendered.strftime("%Y-%m-%d %H:%M:%S") + f".{value % 1000:03d} 北京时间"


def compose_chunk_summary(
    *,
    dialogue: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    semantic_summary: str,
) -> str:
    """Combine code-owned dialogue evidence with model-owned semantics."""
    from main_agent.memory.episodic.dialogue import render_chunk
    return render_chunk({"dialogue": dialogue, "semantic_summary": semantic_summary})


SummarySource = Literal["brain", "brain_fallback"]
ChunkMergeAction = Literal["extend", "merge", "new", "split"]


@dataclass(frozen=True)
class SegmentInput:
    """What Brain pushes to MemoryBackend when a segment is sealed."""

    chunk_id: str
    timestamp_ms: int
    session_id: str = ""
    start_ms: int = 0
    end_ms: int = 0
    summary_source: SummarySource = "brain"
    people: tuple[str, ...] = ()
    summary: str = ""
    uncertainty: tuple[str, ...] = ()
    refs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Ignore retired fields from older callers or recovered work.
        retired = {"segment_summary", "segment_summary_repaired", "monitor_segment_summary_call_id"}
        object.__setattr__(self, "refs", {k: v for k, v in self.refs.items() if k not in retired})

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SegmentInput":
        people = tuple(_str_list(payload.get("people")))
        chunk_id = str(payload.get("chunk_id") or payload.get("segment_id") or "").strip()
        return cls(
            chunk_id=chunk_id or f"chunk_{format_time_text(payload.get('timestamp_ms') or now_ms()).replace(' ', '_').replace(':', '').replace('-', '')}",
            timestamp_ms=_int(payload.get("timestamp_ms") or payload.get("end_ms") or payload.get("source_ts")),
            session_id=str(payload.get("session_id") or "").strip(),
            start_ms=_int(payload.get("start_ms")),
            end_ms=_int(payload.get("end_ms")),
            summary_source=str(payload.get("summary_source") or "brain_fallback").strip() or "brain_fallback",
            people=people,
            summary=str(payload.get("summary") or "").strip(),
            uncertainty=tuple(_str_list(payload.get("uncertainty"))),
            refs=dict(payload.get("refs") or {}) if isinstance(payload.get("refs"), dict) else {},
        )


@dataclass(frozen=True)
class ChunkEntry:
    """One Brain-sealed segment stored in memory."""

    timestamp: str
    chunk_id: str
    session_id: str = ""
    start_ms: int = 0
    end_ms: int = 0
    people: tuple[str, ...] = ()
    summary_source: SummarySource = "brain"
    summary: str = ""
    semantic_summary: str = ""
    uncertainty: tuple[str, ...] = ()
    dialogue: tuple[dict[str, Any], ...] = ()
    consolidated: bool = False
    source_chunk_ids: tuple[str, ...] = ()
    media_spans: tuple[dict[str, Any], ...] = ()
    frame_ids: tuple[str, ...] = ()
    merge_action: ChunkMergeAction = "new"
    revision: int = 1
    segment_history: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ChunkMergeDecision:
    """Validated MemoryBackend decision for one incoming physical chunk."""

    action: ChunkMergeAction = "new"
    reason: str = ""
    summary: str = ""
    boundary_ms: int = 0
    next_event_summary: str = ""
    boundary_uncertain: bool = False


@dataclass(frozen=True)
class MemoryIngestResult:
    """Canonical memory rows produced after ingesting one Brain summary."""

    action: ChunkMergeAction = "new"
    canonical_chunks: tuple[ChunkEntry, ...] = ()
    absorbed_chunk_ids: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class IdentityMemory:
    """Fast, person-bound identity inferred directly from perception evidence."""

    name: str = ""
    description: str = ""
    confidence: float = 0.0
    formed_at_ms: int = 0


@dataclass(frozen=True)
class PersonMemory:
    person_id: str
    identity: IdentityMemory | None = None
    facts: tuple[str, ...] = ()
    last_seen_at_ms: int = 0
    last_seen: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryView:
    """Retrieval result returned to Brain."""

    people: tuple[PersonMemory, ...] = ()
    general_facts: tuple[str, ...] = ()
    recent_chunks: tuple[ChunkEntry, ...] = ()

    def to_prompt_dict(self, *, max_chars: int = 0, current_time_ms: int = 0) -> dict[str, Any]:
        """Return the single Brain-facing memory payload."""
        view = _budgeted_view(self, max_chars=max_chars)
        return {
            "text": _memory_text(view),
            "people_context": {
                person.person_id: _person_to_dict(
                    person,
                    current_time_ms=current_time_ms,
                )
                for person in view.people
            },
            "general_facts": list(view.general_facts),
            "recent_chunks": [_chunk_to_dict(chunk) for chunk in view.recent_chunks],
        }


@dataclass(frozen=True)
class ConsolidationResult:
    person_id: str
    added_facts: int
    skipped: int


# ── Internal helpers ──


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item or "").strip() and str(item).strip() != "（无）"]


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _person_to_dict(person: PersonMemory, *, current_time_ms: int = 0) -> dict[str, Any]:
    payload = {
        "person_id": person.person_id,
        "identity": _identity_to_dict(person.identity) if person.identity is not None else None,
        "facts": list(person.facts),
    }
    if person.person_id.startswith(("subject_", "sub_")):
        payload["subject_id"] = person.person_id
    if person.last_seen:
        payload["last_seen"] = deepcopy(person.last_seen)
    if person.last_seen_at_ms > 0:
        reference_ms = int(current_time_ms or now_ms())
        payload.update({
            "last_seen_at_ms": person.last_seen_at_ms,
            "last_seen_time": _beijing_time_text(person.last_seen_at_ms),
            "last_seen_ago": _elapsed_time_text(reference_ms - person.last_seen_at_ms),
        })
    return payload


def _beijing_time_text(ts_ms: int) -> str:
    beijing_tz = timezone(timedelta(hours=8))
    value = datetime.fromtimestamp(int(ts_ms) / 1000, tz=beijing_tz)
    return value.strftime("%Y年%m月%d日 %H:%M:%S 北京时间")


def _elapsed_time_text(delta_ms: int) -> str:
    total_seconds = max(0, int(delta_ms) // 1000)
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    text = "".join(f"{value}{unit}" for value, unit in
                   ((hours, "时"), (minutes, "分"), (seconds, "秒")) if value)
    return text + "前" if text else "刚刚"


def _identity_to_dict(identity: IdentityMemory) -> dict[str, Any]:
    return {
        "name": identity.name,
        "description": identity.description,
        "confidence": identity.confidence,
        "formed_at_ms": identity.formed_at_ms,
    }


def _chunk_to_dict(chunk: ChunkEntry) -> dict[str, Any]:
    return {
        "timestamp": chunk.timestamp,
        "chunk_id": chunk.chunk_id,
        "session_id": chunk.session_id,
        "start_ms": chunk.start_ms,
        "end_ms": chunk.end_ms,
        "people": list(chunk.people),
        "summary_source": chunk.summary_source,
        "summary": chunk.summary,
        "semantic_summary": chunk.semantic_summary,
        "uncertainty": list(chunk.uncertainty),
        "dialogue": [dict(item) for item in chunk.dialogue],
        "consolidated": chunk.consolidated,
        "source_chunk_ids": list(chunk.source_chunk_ids),
        "media_spans": [dict(item) for item in chunk.media_spans],
        "frame_ids": list(chunk.frame_ids),
        "merge_action": chunk.merge_action,
        "revision": chunk.revision,
        "segment_history": [dict(item) for item in chunk.segment_history],
    }


def _memory_text(view: MemoryView) -> str:
    parts: list[str] = []
    for person in view.people:
        items: list[str] = []
        if person.identity is not None:
            identity = person.identity
            label = identity.name or "身份未命名"
            detail = f"；{identity.description}" if identity.description else ""
            items.append(f"身份：{label}{detail}（置信度 {identity.confidence:.2f}）")
        items.extend(person.facts)
        if items:
            parts.append(f"## {person.person_id}\n" + "\n".join(f"- {item}" for item in items))
    if view.general_facts:
        parts.append("## 通用记忆\n" + "\n".join(f"- {fact}" for fact in view.general_facts))
    return "\n\n".join(parts).strip()


def _budgeted_view(view: MemoryView, *, max_chars: int) -> MemoryView:
    if max_chars <= 0:
        return view

    remaining = max_chars
    people: list[PersonMemory] = []
    for person in view.people:
        heading_cost = len(person.person_id) + 4
        identity = person.identity
        if identity is not None:
            identity_cost = (
                len(identity.name)
                + len(identity.description)
                + len(str(identity.formed_at_ms))
                + 32
                + heading_cost
            )
            if identity_cost <= remaining:
                remaining -= identity_cost
            else:
                identity = None
        last_seen_at_ms = int(person.last_seen_at_ms or 0)
        if last_seen_at_ms > 0:
            remaining = max(0, remaining - len(str(last_seen_at_ms)) - 64 - heading_cost)
        last_seen = person.last_seen
        if last_seen:
            cost = len(json.dumps(last_seen, ensure_ascii=False))
            if cost <= remaining:
                remaining -= cost
            else:
                last_seen = {}
        facts: list[str] = []
        for fact in person.facts:
            cost = len(fact) + 3 + (heading_cost if identity is None and not facts else 0)
            if cost > remaining:
                continue
            facts.append(fact)
            remaining -= cost
        if identity is not None or facts or last_seen_at_ms > 0:
            people.append(PersonMemory(
                person_id=person.person_id,
                identity=identity,
                facts=tuple(facts),
                last_seen_at_ms=last_seen_at_ms,
                last_seen=last_seen,
            ))

    general_facts: list[str] = []
    for fact in view.general_facts:
        cost = len(fact) + 3 + (8 if not general_facts else 0)
        if cost > remaining:
            continue
        general_facts.append(fact)
        remaining -= cost

    chunks: list[ChunkEntry] = []
    for chunk in view.recent_chunks:
        cost = len(chunk.timestamp) + len(chunk.summary) + 6
        if cost > remaining:
            continue
        chunks.append(chunk)
        remaining -= cost

    return MemoryView(
        people=tuple(people),
        general_facts=tuple(general_facts),
        recent_chunks=tuple(chunks),
    )
