# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded context and evidence-checked incremental object writes."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import sqlite3
from copy import deepcopy
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from main_agent.memory.objects.model import ObjectMemoryRecord, observation_location, snapshot_time
from main_agent.memory.storage.objects import ObjectQuery, ObjectUpdate, ObjectStoreUnavailable, RecordConflictError
from main_agent.prompts.object_memory import render_object_history
from main_agent.memory.objects.records import build_record, capture_location, has_coordinates, prepare_frame, save_frames
from main_agent.memory.people.keys import is_person_id


FIELDS = {"category", "description", "location_text", "owner_name", "owner_subject_id"}


def validate_response(value, limit):
    if not isinstance(value, dict) or set(value) - {"new_records", "updates", "seen"}:
        raise ValueError("expected new_records, updates and/or seen")
    result = {key: value.get(key, []) for key in ("new_records", "updates", "seen")}
    if any(not isinstance(rows, list) for rows in result.values()):
        raise ValueError("object operations must be arrays")
    if sum(map(len, result.values())) > limit:
        raise ValueError("object response exceeds limit")
    for kind, rows in result.items():
        allowed = (FIELDS | {"frame_ref", "statement_refs"} if kind == "new_records" else
                   {"ref", "changes", "frame_ref", "statement_refs"} if kind == "updates" else {"ref", "frame_ref"})
        for row in rows:
            if not isinstance(row, dict) or set(row) - allowed:
                raise ValueError("unknown object operation field")
            if kind != "new_records" and (not isinstance(row.get("ref"), str) or not row["ref"]):
                raise ValueError("object operation requires a history reference")
            fields = row if kind == "new_records" else row.get("changes", {})
            if kind == "updates" and (not isinstance(fields, dict) or not fields or set(fields) - FIELDS):
                raise ValueError("updates require nonempty allowed changes")
            if kind == "new_records" and not {"category", "description"} <= set(fields):
                raise ValueError("new records require category and description")
            for key in FIELDS & set(fields):
                item = fields[key]
                if item is None and key not in {"category", "description"}:
                    continue
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("invalid object content")
            if "statement_refs" in row and (not isinstance(row["statement_refs"], list)
                    or not row["statement_refs"] or any(not isinstance(ref, str) or not ref for ref in row["statement_refs"])):
                raise ValueError("statement_refs must be a nonempty list of references")
            if "frame_ref" in row and (not isinstance(row["frame_ref"], str) or not row["frame_ref"]):
                raise ValueError("frame_ref must be a reference")
            if not row.get("frame_ref") and not row.get("statement_refs"):
                raise ValueError("object operation requires current evidence")
    return result


async def history_context(service, frames, session_id, before_ms):
    cfg = service.config
    if before_ms <= 0:
        return [], {}, False
    points = []
    located_frames = False
    for frame in sorted(frames.values(), key=lambda f: f.timestamp_ms):
        location = capture_location(frame, cfg.location_max_age_ms)
        if not has_coordinates(location):
            continue
        pose = location.get("observer_pose") or location.get("pose") or {}
        try:
            x, y = float(pose["x_m"]), float(pose["y_m"])
        except (KeyError, TypeError, ValueError):
            continue
        map_id, coordinate_frame = location.get("map_id"), location.get("coordinate_frame")
        if not map_id or not coordinate_frame or not math.isfinite(x) or not math.isfinite(y):
            continue
        if cfg.map_id and map_id != cfg.map_id:
            continue
        located_frames = True
        point = dict(x=x, y=y, map_id=map_id, coordinate_frame=coordinate_frame, radius_m=cfg.nearby_radius_m)
        if not any(p["map_id"] == map_id and p["coordinate_frame"] == coordinate_frame
                   and math.hypot(p["x"]-x, p["y"]-y) <= cfg.nearby_radius_m / 2 for p in points):
            points.append(point)
    truncated = len(points) > cfg.history_location_sample_limit
    if truncated:
        count = cfg.history_location_sample_limit
        points = [points[round(i*(len(points)-1)/(count-1))] for i in range(count)] if count > 1 else points[-1:]
    queries = [ObjectQuery(start_ms=max(0, before_ms-cfg.history_recent_window_sec*1000),
        end_ms=before_ms, session_id=session_id, visual_only=True, limit=cfg.history_recent_limit)]
    queries.extend(ObjectQuery(end_ms=before_ms, coordinates=p, visual_only=True, limit=cfg.history_nearby_limit) for p in points)
    candidate_search = getattr(service.store, "search_candidates", None)
    search = candidate_search or service.store.search
    pages = await asyncio.gather(*(search(query) for query in queries))
    truncated |= any(page["truncated"] or page.get("incomplete", False) for page in pages)
    recent = pages[0]["records"]
    nearby = {row["id"]: row for page in pages[1:] for row in page["records"]}
    ordered = sorted(nearby.values(), key=lambda row: (row.get("last_seen_at_ms") or 0, row["id"]), reverse=True)
    truncated |= len(ordered) > cfg.history_nearby_limit
    ordered = ordered[:cfg.history_nearby_limit]
    selected = {row["id"]: row for row in [*ordered, *recent] if snapshot_time(row) < before_ms}
    truncated |= len(selected) > cfg.history_total_limit
    selected = list(selected.values())[:cfg.history_total_limit]
    recent_ids = {row["id"] for row in recent}
    if candidate_search:
        # Hydrate only the bounded union, not each overlapping location page.
        loaded = await service.store.read_candidates(selected)
        selected = loaded["records"]
        truncated |= loaded["incomplete"]
    display, refs = [], {}
    # Apply the budget in priority order, then render admitted rows chronologically.
    for row in selected:
        ref = f"H{len(refs)+1}"
        projected = {key: row.get(key) for key in FIELDS}
        projected.update(ref=ref, timestamp_ms=row.get("last_seen_at_ms") or row["timestamp_ms"],
            source_kind=row["source"]["kind"], origins=[label for label, found in (
                ("附近", row["id"] in nearby), ("近期", row["id"] in recent_ids)) if found],
            location_backfill_allowed=located_frames and not has_coordinates(observation_location(row)),
            refresh_allowed=not row.get("last_seen_at_ms") or before_ms-row["last_seen_at_ms"] >= cfg.seen_refresh_interval_sec*1000)
        if len(render_object_history([*display, projected])) > cfg.history_max_chars:
            truncated = True
            continue
        display.append(projected)
        refs[ref] = {"record": ObjectMemoryRecord.parse(row), "refresh_allowed": projected["refresh_allowed"]}
    display.sort(key=lambda row: (row["timestamp_ms"], row["ref"]))
    return display, refs, truncated


def statement_snapshot(row, statements, session_id):
    refs = row.get("statement_refs", [])
    if any(ref not in statements for ref in refs):
        raise ValueError("unknown statement reference")
    turns = sorted((statements[ref] for ref in dict.fromkeys(refs)), key=lambda turn: turn["ts_ms"])
    if not turns:
        return None
    return SimpleNamespace(session_id=session_id,
        source_input_id=turns[0]["event_id"] if len(turns) == 1 else ",".join(turn["event_id"] for turn in turns),
        input_text="\n".join(turn["text"] for turn in turns), source_timestamp_ms=turns[-1]["ts_ms"])


async def build_operations(service, payload, refs, frames, statements, known_subjects, session_id, segment_id):
    creates, updates, images = [], {}, {}
    targets = [refs[row["ref"]]["record"].id for kind in ("updates", "seen") for row in payload[kind] if row["ref"] in refs]
    current = await service.store.get_many(targets) if targets else {}
    operations = [(kind, index, row) for kind, rows in payload.items() for index, row in enumerate(rows)]
    def event_time(operation):
        _, _, row = operation
        frame = frames.get(row.get("frame_ref"))
        times = [frame.timestamp_ms] if frame else []
        times.extend(statements[ref]["ts_ms"] for ref in row.get("statement_refs", []) if ref in statements)
        return max(times, default=0)
    operations.sort(key=event_time)
    owners = {}
    for kind, index, row in operations:
        frame = frames.get(row.get("frame_ref"))
        if row.get("frame_ref") and frame is None:
            raise ValueError("unknown current frame reference")
        if frame and service.config.allowed_sources and frame.metadata.get("capture_source_id", "") not in service.config.allowed_sources:
            raise ValueError("frame source is not allowed")
        snapshot = statement_snapshot(row, statements, session_id)
        fields = dict(row if kind == "new_records" else row.get("changes", {}))
        fields = {key: value.strip() if isinstance(value, str) else value for key, value in fields.items() if key in FIELDS}
        original = old = None
        if kind != "new_records":
            target = refs.get(row["ref"])
            if target is None:
                raise ValueError("unknown history reference")
            original = current.get(target["record"].id)
            if original is None:
                raise RecordConflictError("object disappeared before update")
            if original.revision != target["record"].revision:
                raise RecordConflictError("object changed since prompt was built")
            old = updates.get(original.id, original)
            if event_time((kind, index, row)) < snapshot_time(old):
                continue
            fields = {key: value for key, value in fields.items() if getattr(old, key) != value}
            if not fields:
                kind = "seen"
            if kind == "seen":
                if not frame:
                    continue
                location_backfill = (not has_coordinates(observation_location(old))
                    and has_coordinates(capture_location(frame, service.config.location_max_age_ms)))
                if not location_backfill and (not target["refresh_allowed"] or
                        old.last_seen_at_ms and frame.timestamp_ms-old.last_seen_at_ms < service.config.seen_refresh_interval_sec*1000):
                    continue
        owner_changed = bool({"owner_name", "owner_subject_id"} & set(fields))
        if owner_changed and (kind != "new_records" or fields.get("owner_name") or fields.get("owner_subject_id")):
            if snapshot is None:
                raise ValueError("ownership requires current statement_refs")
            if old and "owner_name" in fields and old.owner_subject_id and "owner_subject_id" not in row.get("changes", {}):
                raise ValueError("changed owner name must explicitly retain or clear owner_subject_id")
            owner = fields.get("owner_subject_id")
            if owner:
                # Owners are FaceIdentity person ids already present in the identity context.
                canonical = owner if is_person_id(owner) else ""
                if not canonical or canonical not in known_subjects:
                    raise ValueError("owner must be known in the supplied identity context")
                fields["owner_subject_id"] = canonical
        if any(value is None for value in fields.values()) and kind == "updates" and not snapshot:
            raise ValueError("clearing recorded information requires an explicit statement")
        prepared = None
        if frame:
            if row["frame_ref"] not in images:
                images[row["frame_ref"]] = prepare_frame(frame, service.store.namespace)
            prepared = images[row["frame_ref"]]
        if kind == "new_records":
            key = json.dumps([service.store.namespace, session_id, segment_id, index], ensure_ascii=False)
            creates.append(build_record(str(uuid5(NAMESPACE_URL, key)),
                {**fields, "source_kind": "visual" if frame else "user_statement"}, snapshot=snapshot,
                frame=frame, image_ref=prepared.frame_id if prepared else None, max_age_ms=service.config.location_max_age_ms))
            continue
        value = deepcopy(old.to_dict())
        if kind == "updates":
            value.update(fields)
            value["timestamp_ms"] = event_time((kind, index, row))
            source = value["source"]
            if snapshot:
                source.update(input_id=snapshot.source_input_id, input_text=snapshot.input_text)
            if frame and set(fields) - {"owner_name", "owner_subject_id"}:
                source.update(kind="visual", session_id=session_id,
                    source_id=str(frame.metadata.get("capture_source_id") or ""),
                    frame_id=str(frame.metadata.get("capture_id") or frame.image.id))
                source.pop("capture_location", None)
                location = capture_location(frame, service.config.location_max_age_ms)
                if location:
                    source["capture_location"] = location
                value["image_refs"] = [prepared.frame_id]
            elif not frame:
                source.update(kind="user_statement", session_id=session_id)
            if owner_changed:
                source.pop("ownership", None)
                if value["owner_subject_id"] or value["owner_name"]:
                    source["ownership"] = {"input_id": snapshot.source_input_id, "input_text": snapshot.input_text,
                                           "timestamp_ms": snapshot.source_timestamp_ms}
        if frame and (not old.last_seen_at_ms or frame.timestamp_ms >= old.last_seen_at_ms):
            value.update(first_seen_at_ms=old.first_seen_at_ms or frame.timestamp_ms,
                last_seen_at_ms=frame.timestamp_ms, last_observation={
                    "image_ref": prepared.frame_id, "frame_id": str(frame.metadata.get("capture_id") or frame.image.id),
                    "session_id": session_id, "source_id": str(frame.metadata.get("capture_source_id") or ""),
                    "capture_location": capture_location(frame, service.config.location_max_age_ms)})
        updates[old.id] = ObjectMemoryRecord.parse(value)
    changes = []
    for key, record in updates.items():
        value = record.to_dict()
        mutation = hashlib.sha256(json.dumps([service.store.namespace, segment_id, key, value],
                                             sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        value.update(revision=current[key].revision+1, last_mutation_id=mutation)
        changes.append(ObjectUpdate(key, current[key].revision, mutation, ObjectMemoryRecord.parse(value)))
    used = {ref for record in [*creates, *(change.record for change in changes)]
            for ref in [*record.image_refs, (record.last_observation or {}).get("image_ref")] if ref}
    return creates, changes, [image for image in images.values() if image.frame_id in used]


async def commit_operations(service, creates, updates, images):
    ids = [row.id for row in creates] + [row.record_id for row in updates]
    existing = await service.store.get_many([row.id for row in creates]) if creates else {}
    # A durable plan owns these deterministic creation IDs; never restore an
    # initial snapshot over a subsequently updated record during recovery.
    creates = [row for row in creates if row.id not in existing or existing[row.id].revision == 1]
    current = await service.store.get_many([row.record_id for row in updates]) if updates else {}
    updates = [row for row in updates if not (
        row.record_id in current and current[row.record_id].revision > row.expected_revision
        and snapshot_time(current[row.record_id]) > snapshot_time(row.record))]
    prepare = getattr(service.store, "prepare", None)
    vectors = None
    if creates and prepare:
        results = await asyncio.gather(save_frames(images, service.frame_store), prepare(creates), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        vectors = results[1]
    else:
        await save_frames(images, service.frame_store)
    for attempt in range(3):
        try:
            results = await service.store.put_many(creates, **({"prepared_vectors": vectors} if prepare else {})) if creates else {}
            results.update(await service.store.update_many(updates) if updates else {})
            if any(row["status"] == "conflict" for row in results.values()):
                raise RecordConflictError("object update conflicted")
            if any(not row["persisted"] for row in results.values()):
                raise ObjectStoreUnavailable("object writes are unconfirmed")
            return ids
        except (OSError, sqlite3.OperationalError, ObjectStoreUnavailable):
            if attempt == 2:
                raise
            await asyncio.sleep(.05 * (attempt+1))
