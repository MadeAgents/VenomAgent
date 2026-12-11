# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Direct note writes; no planning model, mission or persistent request queue."""
from __future__ import annotations

import asyncio
import json
from uuid import NAMESPACE_URL, uuid5

from main_agent.memory.objects.records import build_record, prepare_frame, save_frames
from main_agent.memory.storage.objects import ObjectStoreUnavailable
from main_agent.memory.contracts import MemoryBackendPort
from main_agent.memory.people.keys import is_person_id


def validate_note(arguments):
    if not isinstance(arguments, dict) or arguments.get("kind") not in {"fact", "object"}:
        raise ValueError("kind must be fact or object")
    kind = arguments["kind"]
    if set(arguments) != {"kind", "text" if kind == "fact" else "object"}:
        raise ValueError("provide only kind and its corresponding text/object")
    if kind == "fact":
        if not isinstance(arguments["text"], str) or not arguments["text"].strip():
            raise ValueError("fact text is required")
        return
    fields = arguments["object"]
    if (not isinstance(fields, dict) or not {"category", "description", "source_kind"} <= set(fields)
            or set(fields) - {"category", "description", "source_kind", "location_text", "owner_subject_id", "owner_name"}):
        raise ValueError("invalid object fields")
    if fields["source_kind"] not in {"visual", "user_statement"}:
        raise ValueError("object.source_kind must be visual or user_statement")
    for key in ("category", "description"):
        if not isinstance(fields[key], str) or not fields[key].strip():
            raise ValueError(f"object.{key} is required")
    for key in ("location_text", "owner_subject_id", "owner_name"):
        if key in fields and fields[key] is not None and (not isinstance(fields[key], str) or not fields[key].strip()):
            raise ValueError(f"object.{key} must be a nonempty string or null")


class NoteWriter:
    def __init__(self, backend: MemoryBackendPort, objects, fact_writer, frame_store, *, timeout_sec=10):
        self.backend, self.objects, self.fact_writer, self.frame_store = backend, objects, fact_writer, frame_store
        self.timeout_sec = timeout_sec

    async def write(self, arguments, context):
        validate_note(arguments)
        try:
            if arguments["kind"] == "fact":
                count = await self.fact_writer(arguments["text"].strip())
                return {"status": "saved" if count else "unchanged", "persisted": True}
            if self.objects is None:
                return {"status": "failed", "persisted": False, "reason": "object_memory_disabled"}
            return await self._object(arguments["object"], context)
        except asyncio.TimeoutError:
            return {"status": "unconfirmed" if arguments["kind"] == "fact" else "failed",
                    "persisted": False, "reason": "write_confirmation_timed_out" if arguments["kind"] == "fact"
                    else "source_or_identity_timed_out"}
        except Exception as exc:
            return {"status": "failed", "persisted": False, "error_type": type(exc).__name__}

    async def _object(self, fields, context):
        snapshots = tuple(getattr(context, "source_snapshots", ()) or ())
        anchor = getattr(context, "source_input_id", "")
        if anchor:
            snapshots = tuple(s for s in snapshots if s.source_input_id == anchor)
        if len(snapshots) != 1:
            return {"status": "needs_clarification", "persisted": False, "reason": "original_input_is_ambiguous"}
        snapshot = snapshots[0]
        if snapshot.session_id != context.session_id or not snapshot.input_text.strip():
            return {"status": "needs_clarification", "persisted": False, "reason": "original_input_unavailable"}
        fields = dict(fields)
        logical_fields = dict(fields)
        owner = fields.get("owner_subject_id")
        if owner:
            # The owner is a FaceIdentity person id (person_0001); names alone are not identities.
            if not is_person_id(owner):
                return {"status": "needs_clarification", "persisted": False, "reason": "canonical_owner_required"}
        frame = None
        if fields["source_kind"] == "visual":
            frames = tuple(f for f in snapshot.frames if f.image is not None
                           and f.session_id == snapshot.session_id and f.timestamp_ms <= snapshot.source_timestamp_ms)
            if len(frames) != 1:
                return {"status": "needs_clarification", "persisted": False, "reason": "one_original_image_required"}
            frame = frames[0]
        # Original input + payload identifies the logical write even if transport
        # assigns a new call ID. Never deduplicate separate user statements.
        key = json.dumps([self.objects.store.namespace, snapshot.session_id, snapshot.source_input_id,
                          logical_fields], sort_keys=True, ensure_ascii=False)
        record_id = str(uuid5(NAMESPACE_URL, key))
        store = self.objects.store
        prepared_frame = prepare_frame(frame, store.namespace) if frame else None
        image_ref = prepared_frame.frame_id if prepared_frame else None
        record = build_record(record_id, fields, snapshot=snapshot, frame=frame, image_ref=image_ref,
                              max_age_ms=self.objects.config.location_max_age_ms)
        vectors = None
        prepare = getattr(store, "prepare", None)
        async def prepare_write():
            if prepare:
                results = await asyncio.gather(save_frames([prepared_frame] if prepared_frame else [], self.frame_store),
                                               prepare([record]), return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                return results[1]
            await save_frames([prepared_frame] if prepared_frame else [], self.frame_store)
        vectors = await asyncio.wait_for(prepare_write(), self.timeout_sec)
        try:
            if prepare:
                outcome = (await asyncio.wait_for(store.put_many([record], prepared_vectors=vectors, priority=0),
                                                 self.timeout_sec))[record.id]
                if not outcome["persisted"]:
                    raise ObjectStoreUnavailable("object write is unconfirmed")
                return {**outcome, "id": record.id}
            status = await asyncio.wait_for(store.put(record), self.timeout_sec)
        except (asyncio.TimeoutError, ObjectStoreUnavailable):
            # A cancelled to_thread may still commit. Confirm by the SAME ID;
            # absence during a race means unconfirmed, not a definitely failed write.
            try:
                saved = await asyncio.wait_for(store.get(record_id), self.timeout_sec)
            except Exception:
                saved = None
            if saved is None or saved.to_dict() != record.to_dict():
                return {"status": "unconfirmed", "persisted": False, "id": record_id}
            status = "saved"
        return {"status": status, "persisted": True, "id": record_id}
