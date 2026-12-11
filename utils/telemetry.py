# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Structured, non-blocking observability writer for Venom."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import queue
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from .serialization import to_jsonable


_interaction_id: ContextVar[str] = ContextVar("monitor_interaction_id", default="")
_interaction_source: ContextVar[str] = ContextVar("monitor_interaction_source", default="")
_session_id: ContextVar[str] = ContextVar("monitor_session_id", default="")
_session_instance_id: ContextVar[str] = ContextVar("monitor_session_instance_id", default="")
_session_log_enabled: ContextVar[bool | None] = ContextVar("monitor_session_log_enabled", default=None)
_llm_round: ContextVar[int] = ContextVar("monitor_llm_round", default=0)
_session_monitoring: dict[str, bool] = {}


def monitor_enabled(*, default: bool | None = None) -> bool:
    """Explicit MONITOR_ENABLED env wins; otherwise default to enabled."""
    value = os.getenv("MONITOR_ENABLED", "auto").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    if value not in {"", "auto"}:
        raise ValueError("MONITOR_ENABLED must be auto, 1, or 0")
    if default is not None:
        return default
    return True


def set_session_monitoring(session_id: str, enabled: bool | None) -> bool:
    enabled = monitor_enabled(default=enabled)
    _session_monitoring[session_id] = enabled
    return enabled


def clear_session_monitoring(session_id: str) -> None:
    _session_monitoring.pop(session_id, None)


@contextmanager
def monitor_session(session_id: str, *, instance_id: str | None = None, enabled: bool | None = None):
    """Carry session identity into startup, background tasks and cleanup."""
    previous = _session_id.get()
    token = _session_id.set(session_id)
    instance = _session_instance_id.set(instance_id if instance_id is not None else (
        _session_instance_id.get() if previous == session_id else ""))
    logging = _session_log_enabled.set(enabled if enabled is not None else (
        _session_log_enabled.get() if previous == session_id else None))
    try:
        yield
    finally:
        _session_log_enabled.reset(logging)
        _session_instance_id.reset(instance)
        _session_id.reset(token)


@contextmanager
def lifecycle_stage(name: str, *, phase: str = "startup", **attributes: Any):
    """Record an in-flight stage immediately, and its duration even on failure.

    This only enqueues metadata. Async work may yield inside the context;
    durations describe the caller's wait, not CPU time or event-loop blocking.
    """
    started_ms = int(time.time() * 1000)
    started = time.perf_counter()
    stage_id = uuid4().hex
    fields = {"component": "lifecycle", "stage": name, "stage_id": stage_id, "phase": phase, **attributes}
    record_event("lifecycle.stage_started", {**fields, "status": "running"})
    status, error = "completed", {}
    try:
        yield
    except BaseException as exc:
        status = "cancelled" if type(exc).__name__ in {"CancelledError", "GeneratorExit"} else "failed"
        error = {"error_type": type(exc).__name__, "error": str(exc)[:2000]}
        raise
    finally:
        duration = (time.perf_counter() - started) * 1000
        record_event("lifecycle.stage_finished", {
            **fields, **error, "status": status, "duration_ms": round(duration, 3),
            "started_timestamp_ms": started_ms,
        })
        record_span(name, duration, category=phase, status=status,
                    started_timestamp_ms=started_ms, attributes={**fields, **error})


def _session_monitor_enabled(session_id: str | None = None) -> bool:
    if (not session_id or session_id == _session_id.get()) and _session_log_enabled.get() is not None:
        return monitor_enabled(default=_session_log_enabled.get())
    return monitor_enabled(default=_session_monitoring.get(session_id or _session_id.get(), True))


def _now_fields() -> dict[str, Any]:
    now = datetime.now().astimezone()
    return {
        "date_local": now.date().isoformat(),
        "occurred_at": now.isoformat(timespec="milliseconds"),
        "timezone": str(now.tzinfo),
        "timestamp_ms": int(now.timestamp() * 1000),
        "monotonic_ns": time.monotonic_ns(),
    }


def _jsonable(value: Any) -> Any:
    """Backward-compatible alias for the shared observability serializer."""
    return to_jsonable(value)


@dataclass(frozen=True)
class InteractionBinding:
    interaction: Token[str]
    source: Token[str]
    session: Token[str]
    llm_round: Token[int]


class MonitorWriter:
    """One background writer for JSONL, compressed LLM details and media."""

    _FILES = {
        "run": "run.jsonl",
        "interaction": "interactions.jsonl",
        "span": "spans.jsonl",
        "state": "states.jsonl",
        "llm_call": "llm_calls.jsonl",
        "summary": "summaries.jsonl",
        "event": "events.jsonl",
        "error": "errors.jsonl",
        "media": "media-manifest.jsonl",
    }

    def __init__(self, root: str | Path = "data/monitor", *, max_queue: int = 20_000) -> None:
        self.root = Path(root)
        self.run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:4]}"
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._run, name="venom-monitor-writer", daemon=True)
        self._started = False
        self._dropped = 0
        self._first_audio: dict[str, int] = {}
        self._interaction_started: dict[str, int] = {}
        self._lock = threading.Lock()
        self._artifact_connection: sqlite3.Connection | None = None
        self._artifact_date_dir: Path | None = None
        self._active_date_dir: Path | None = None
        self._archive_thread = threading.Thread(
            target=self._archive_stale_dates,
            name="venom-monitor-archive",
            daemon=True,
        )
        try:
            rotate_mb = max(1, int(os.getenv("MONITOR_JSONL_ROTATE_MB", "64")))
        except ValueError:
            rotate_mb = 64
        self._rotate_bytes = rotate_mb * 1024 * 1024
        try:
            self._hot_days = max(1, int(os.getenv("MONITOR_HOT_DAYS", "3")))
        except ValueError:
            self._hot_days = 3
    @property
    def dropped_count(self) -> int:
        return self._dropped

    def start(self, payload: dict[str, Any] | None = None) -> None:
        if self._started or not monitor_enabled(default=True):
            return
        self._started = True
        self.run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:4]}"
        self._thread.start()
        self._archive_thread.start()
        self.emit("run", "run.started", payload or {})

    def stop(self, payload: dict[str, Any] | None = None) -> None:
        if not self._started:
            return
        self.emit("run", "run.finished", {
            "dropped_count": self._dropped,
            **(payload or {}),
        })
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=5.0)
        self._archive_thread.join(timeout=30.0)
        self._started = False

    def emit(
        self,
        record_type: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        interaction_id: str | None = None,
        source: str | None = None,
        session_id: str | None = None,
        artifact: dict[str, Any] | None = None,
    ) -> None:
        effective_session = session_id or (payload or {}).get("session_id") or _session_id.get()
        if not self._started or not _session_monitor_enabled(effective_session):
            return
        record = {
            "schema_version": 1,
            "record_type": record_type,
            "event_type": event_type,
            "run_id": self.run_id,
            "interaction_id": interaction_id if interaction_id is not None else _interaction_id.get(),
            "source": source if source is not None else _interaction_source.get(),
            "session_id": session_id if session_id is not None else _session_id.get(),
            "session_instance_id": _session_instance_id.get(),
            **_now_fields(),
            **_jsonable(payload or {}),
        }
        if artifact is not None:
            record["_artifact"] = artifact
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self._dropped += 1

    def note_first_audio(self, interaction_id: str, timestamp_ms: int) -> None:
        if not interaction_id or not self._started or not _session_monitor_enabled():
            return
        with self._lock:
            self._first_audio.setdefault(interaction_id, timestamp_ms)

    def note_interaction_start(self, interaction_id: str, timestamp_ms: int) -> None:
        if not interaction_id or not self._started or not _session_monitor_enabled():
            return
        with self._lock:
            self._interaction_started[interaction_id] = timestamp_ms

    def interaction_started_at(self, interaction_id: str) -> int | None:
        with self._lock:
            return self._interaction_started.get(interaction_id)

    def first_audio_at(self, interaction_id: str) -> int | None:
        with self._lock:
            return self._first_audio.get(interaction_id)

    def _run(self) -> None:
        try:
            while True:
                record = self._queue.get()
                if record is None:
                    return
                try:
                    self._write(record)
                except Exception:
                    # Observability must never stop the agent.
                    continue
        finally:
            self._close_artifact_store()

    def _write(self, record: dict[str, Any]) -> None:
        artifact = record.pop("_artifact", None)
        date_local = str(record.get("date_local") or datetime.now().date().isoformat())
        date_dir = self.root / date_local
        date_dir.mkdir(parents=True, exist_ok=True)
        if self._active_date_dir is not None and self._active_date_dir != date_dir:
            self._archive_date(self._active_date_dir)
        self._active_date_dir = date_dir
        if artifact is not None:
            detail_ref, media = self._write_llm_artifact(date_dir, artifact)
            record["input_ref"] = detail_ref
            record["media_count"] = len(media)
            record["latest_media_id"] = next(
                (
                    str(item.get("media_id"))
                    for item in reversed(media)
                    if item.get("media_id")
                ),
                "",
            )
        filename = self._FILES.get(str(record.get("record_type")), "events.jsonl")
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        path = date_dir / filename
        self._rotate_jsonl(path, len(line.encode("utf-8")))
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def _rotate_jsonl(self, path: Path, incoming_bytes: int = 0) -> None:
        if not path.is_file() or path.stat().st_size + incoming_bytes <= self._rotate_bytes:
            return
        self._archive_jsonl(path)

    def _archive_date(self, date_dir: Path) -> None:
        for filename in self._FILES.values():
            path = date_dir / filename
            if path.is_file() and path.stat().st_size:
                self._archive_jsonl(path)

    def _archive_stale_dates(self) -> None:
        """Backfill gzip archives while retaining three local calendar days hot."""
        cutoff = datetime.now().astimezone().date() - timedelta(
            days=self._hot_days - 1,
        )
        try:
            date_dirs = list(self.root.iterdir())
        except OSError:
            return
        for date_dir in date_dirs:
            if not date_dir.is_dir():
                continue
            try:
                directory_date = datetime.strptime(
                    date_dir.name,
                    "%Y-%m-%d",
                ).date()
            except ValueError:
                continue
            if directory_date < cutoff:
                self._archive_date(date_dir)

    @staticmethod
    def _archive_jsonl(path: Path) -> None:
        stem = path.stem
        pattern = f"{stem}.*.jsonl*"
        sequence = 0
        for candidate in path.parent.glob(pattern):
            parts = candidate.name.split(".")
            if len(parts) >= 3 and parts[1].isdigit():
                sequence = max(sequence, int(parts[1]))
        raw_segment = path.parent / f"{stem}.{sequence + 1:06d}.jsonl"
        compressed = raw_segment.with_suffix(raw_segment.suffix + ".gz")
        temporary = compressed.with_suffix(compressed.suffix + ".tmp")
        try:
            os.replace(path, raw_segment)
        except OSError:
            return
        try:
            with raw_segment.open("rb") as source, temporary.open("wb") as output:
                with gzip.GzipFile(
                    fileobj=output,
                    mode="wb",
                    compresslevel=6,
                    mtime=0,
                ) as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            os.replace(temporary, compressed)
            raw_segment.unlink()
        except Exception:
            try:
                temporary.unlink()
            except OSError:
                pass
            # Keep the uncompressed segment if compression fails.
            return

    def _write_llm_artifact(
        self,
        date_dir: Path,
        artifact: dict[str, Any],
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        call_id = str(artifact.get("call_id") or f"llm_{uuid4().hex[:12]}")
        messages, media = self._normalise_messages(date_dir, artifact.get("messages") or [])
        detail = {
            "schema_version": 1,
            "call_id": call_id,
            "purpose": artifact.get("purpose", "decision"),
            "component": artifact.get("component", ""),
            "tag": artifact.get("tag", ""),
            "messages": messages,
            "response_text": artifact.get("response_text", ""),
            "tool_calls": _jsonable(artifact.get("tool_calls") or []),
            "reasoning_omitted": True,
        }
        raw = json.dumps(
            detail,
            ensure_ascii=False,
            default=str,
            separators=(",", ":"),
        ).encode("utf-8")
        compressed = gzip.compress(raw, compresslevel=6, mtime=0)
        connection = self._artifact_store(date_dir)
        with connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO llm_artifacts (
                    call_id, codec, payload, raw_size, stored_size, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    call_id,
                    "gzip-json",
                    compressed,
                    len(raw),
                    len(compressed),
                    datetime.now().astimezone().isoformat(timespec="milliseconds"),
                ),
            )
        return {
            "store": "artifacts",
            "kind": "llm_call",
            "id": call_id,
        }, media

    def _normalise_messages(
        self,
        date_dir: Path,
        messages: list[Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        output: list[dict[str, Any]] = []
        manifest: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, Mapping):
                role = str(message.get("role") or "unknown")
                content = message.get("content", "")
                calls = message.get("tool_calls")
                call_id = message.get("tool_call_id")
            else:
                role = str(getattr(message, "role", "unknown") or "unknown")
                content = getattr(message, "content", "")
                calls = getattr(message, "tool_calls", None)
                call_id = getattr(message, "tool_call_id", None)
            rendered: Any = content
            if isinstance(content, list):
                rendered = []
                for position, item in enumerate(content):
                    if isinstance(item, Mapping) and item.get("type") == "image_url":
                        ref = self._persist_image(date_dir, dict(item), position)
                        if ref:
                            kind = str(item.get("kind") or "").strip()
                            if kind:
                                ref = {**ref, "kind": kind}
                            rendered.append({"type": "image_ref", **ref})
                            manifest.append(ref)
                        else:
                            rendered.append({"type": "image_ref", "unresolved": True})
                    else:
                        rendered.append(_jsonable(item))
            output.append({
                "role": role,
                "content": rendered,
                "tool_calls": _jsonable(calls) if calls else None,
                "tool_call_id": call_id,
            })
        return output, manifest

    def _persist_image(
        self,
        date_dir: Path,
        item: dict[str, Any],
        position: int,
    ) -> dict[str, Any] | None:
        image_url = item.get("image_url")
        url = image_url.get("url") if isinstance(image_url, Mapping) else ""
        fallback = item.get("_fallback_image_url")
        data_url = str(url or fallback or "")
        uuid = str(item.get("uuid") or "")
        if not data_url:
            if not uuid:
                return None
            # UUID-aware model clients may omit bytes for a frame already sent
            # in an earlier LLM round.  Resolve that UUID against Monitor's
            # durable mapping so the read-only UI can still render the frame
            # after the agent process (and its in-memory frame cache) exits.
            resolved = self._media_ref_by_uuid(date_dir, uuid, position)
            return resolved or {
                "uuid": uuid,
                "position": position,
                "payload_mode": "uuid_only",
            }
        try:
            header, encoded = data_url.split(",", 1)
            data = base64.b64decode(encoded, validate=False)
        except Exception:
            return {"uuid": uuid, "position": position, "unresolved": True}
        content_type = (
            header.partition(":")[2].partition(";")[0].strip().lower()
            or "image/jpeg"
        )
        digest = hashlib.sha256(data).hexdigest()
        connection = self._artifact_store(date_dir)
        existing = connection.execute(
            """
            SELECT content_type, width, height, stored_size, payload
            FROM media_artifacts
            WHERE media_id = ?
            """,
            (digest,),
        ).fetchone()
        # Before source-exact storage, media_id was the hash of the model input
        # but payload contained a re-encoded WebP thumbnail.  Comparing the
        # bytes also upgrades such a row when the same frame is seen again.
        if existing is not None and bytes(existing[4]) == data:
            self._record_media_uuid(connection, uuid, digest)
            return {
                "media_id": digest,
                "uuid": uuid,
                "position": position,
                "content_type": str(existing[0] or content_type),
                "source_size_bytes": len(data),
                "stored_size_bytes": int(existing[3] or 0),
                "width": int(existing[1] or 0),
                "height": int(existing[2] or 0),
                "payload_mode": "source_exact",
                "artifact_ref": {
                    "store": "artifacts",
                    "kind": "media",
                    "id": digest,
                },
            }
        width = 0
        height = 0
        try:
            from io import BytesIO

            from PIL import Image

            with Image.open(BytesIO(data)) as image:
                width, height = image.size
                image.verify()
        except Exception:
            return {
                "media_id": digest,
                "uuid": uuid,
                "position": position,
                "content_type": content_type,
                "source_size_bytes": len(data),
                "payload_mode": "source_exact_error",
                "unresolved": True,
            }
        with connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO media_artifacts (
                    media_id, content_type, width, height, payload,
                    source_size, stored_size, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    digest,
                    content_type,
                    width,
                    height,
                    data,
                    len(data),
                    len(data),
                    datetime.now().astimezone().isoformat(timespec="milliseconds"),
                ),
            )
        self._record_media_uuid(connection, uuid, digest)
        return {
            "media_id": digest,
            "uuid": uuid,
            "position": position,
            "content_type": content_type,
            "source_size_bytes": len(data),
            "stored_size_bytes": len(data),
            "width": width,
            "height": height,
            "payload_mode": "source_exact",
            "artifact_ref": {
                "store": "artifacts",
                "kind": "media",
                "id": digest,
            },
        }

    def store_media_bytes(self, data: bytes, *, uuid: str = "") -> str:
        """Persist a JPEG that did not go through an LLM message, e.g. WonderBot VL."""

        if not data or not self._started or not _session_monitor_enabled():
            return ""
        date_dir = self.root / datetime.now().astimezone().date().isoformat()
        date_dir.mkdir(parents=True, exist_ok=True)
        token = str(uuid or "").strip() or f"vl:{hashlib.sha256(data).hexdigest()}"
        data_url = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
        ref = self._persist_image(
            date_dir,
            {
                "image_url": {"url": data_url},
                "uuid": token,
            },
            0,
        )
        return str((ref or {}).get("media_id") or "")

    def _record_media_uuid(
        self,
        connection: sqlite3.Connection,
        uuid: str,
        media_id: str,
    ) -> None:
        """Persist the Brain image UUID → Monitor media artifact relation."""
        clean_uuid = str(uuid or "").strip()
        if not clean_uuid:
            return
        with connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO media_uuid_refs (uuid, media_id, created_at)
                VALUES (?, ?, ?)
                """,
                (
                    clean_uuid,
                    media_id,
                    datetime.now().astimezone().isoformat(timespec="milliseconds"),
                ),
            )

    def _media_ref_by_uuid(
        self,
        date_dir: Path,
        uuid: str,
        position: int,
    ) -> dict[str, Any] | None:
        connection = self._artifact_store(date_dir)
        row = connection.execute(
            """
            SELECT m.media_id, m.content_type, m.width, m.height,
                   m.source_size, m.stored_size
            FROM media_uuid_refs AS r
            JOIN media_artifacts AS m ON m.media_id = r.media_id
            WHERE r.uuid = ?
            """,
            (str(uuid),),
        ).fetchone()
        if row is None:
            return None
        return {
            "media_id": str(row[0]),
            "uuid": str(uuid),
            "position": position,
            "content_type": str(row[1] or "image/jpeg"),
            "width": int(row[2] or 0),
            "height": int(row[3] or 0),
            "source_size_bytes": int(row[4] or 0),
            "stored_size_bytes": int(row[5] or 0),
            "payload_mode": "stored_by_uuid",
            "artifact_ref": {
                "store": "artifacts",
                "kind": "media",
                "id": str(row[0]),
            },
        }

    def _artifact_store(self, date_dir: Path) -> sqlite3.Connection:
        date_dir = date_dir.resolve()
        if (
            self._artifact_connection is not None
            and self._artifact_date_dir == date_dir
        ):
            return self._artifact_connection
        self._close_artifact_store()
        database = date_dir / "artifacts.sqlite3"
        connection = sqlite3.connect(database, timeout=3.0)
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA busy_timeout = 3000")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS llm_artifacts (
                call_id TEXT PRIMARY KEY,
                codec TEXT NOT NULL,
                payload BLOB NOT NULL,
                raw_size INTEGER NOT NULL,
                stored_size INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS media_artifacts (
                media_id TEXT PRIMARY KEY,
                content_type TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                payload BLOB NOT NULL,
                source_size INTEGER NOT NULL,
                stored_size INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS media_uuid_refs (
                uuid TEXT PRIMARY KEY,
                media_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_media_uuid_refs_media_id
                ON media_uuid_refs(media_id);
            PRAGMA user_version = 2;
            """
        )
        self._artifact_connection = connection
        self._artifact_date_dir = date_dir
        return connection

    def _close_artifact_store(self) -> None:
        connection = self._artifact_connection
        self._artifact_connection = None
        self._artifact_date_dir = None
        if connection is None:
            return
        try:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        try:
            connection.close()
        except sqlite3.Error:
            pass


_monitor = MonitorWriter()


def get_monitor() -> MonitorWriter:
    return _monitor


def start_monitor(root: str | Path | None = None, *, enabled: bool | None = None,
                  **payload: Any) -> MonitorWriter:
    global _monitor
    if not monitor_enabled(default=enabled):
        return _monitor
    root = root if root is not None else os.getenv("MONITOR_DATA_ROOT") or "data/monitor"
    if not _monitor._started and (
        _monitor.root != Path(root) or _monitor._thread.ident is not None
    ):
        _monitor = MonitorWriter(root)
    _monitor.start(payload)
    return _monitor


def stop_monitor(**payload: Any) -> None:
    _monitor.stop(payload)


def bind_interaction(*, interaction_id: str, source: str, session_id: str) -> InteractionBinding:
    return InteractionBinding(
        interaction=_interaction_id.set(interaction_id),
        source=_interaction_source.set(source),
        session=_session_id.set(session_id),
        llm_round=_llm_round.set(0),
    )


def reset_interaction(binding: InteractionBinding) -> None:
    _interaction_id.reset(binding.interaction)
    _interaction_source.reset(binding.source)
    _session_id.reset(binding.session)
    _llm_round.reset(binding.llm_round)


def next_llm_round() -> int:
    value = _llm_round.get() + 1
    _llm_round.set(value)
    return value


def record_event(event_type: str, payload: dict[str, Any] | None = None, **ids: Any) -> None:
    _monitor.emit("event", event_type, payload, **ids)


def record_error(payload: dict[str, Any], **ids: Any) -> None:
    _monitor.emit("error", "runtime.error", payload, **ids)


def start_interaction(payload: dict[str, Any]) -> None:
    _monitor.note_interaction_start(
        str(payload.get("interaction_id") or _interaction_id.get()),
        int(payload.get("started_timestamp_ms") or time.time() * 1000),
    )
    _monitor.emit("interaction", "interaction.started", payload)


def finish_interaction(payload: dict[str, Any]) -> None:
    interaction_id = str(payload.get("interaction_id") or _interaction_id.get())
    first_audio = _monitor.first_audio_at(interaction_id)
    started_ms = int(payload.get("started_timestamp_ms") or 0)
    if first_audio is not None:
        payload = {
            **payload,
            "first_audio_timestamp_ms": first_audio,
            "first_audio_latency_ms": max(0, first_audio - started_ms) if started_ms else None,
        }
    _monitor.emit("interaction", "interaction.finished", payload, interaction_id=interaction_id)


def record_span(
    name: str,
    duration_ms: float,
    *,
    blocking: bool = True,
    status: str = "completed",
    attributes: dict[str, Any] | None = None,
    started_timestamp_ms: int | None = None,
    finished_timestamp_ms: int | None = None,
    parent_span_id: str = "",
    category: str = "",
    interaction_id: str | None = None,
    source: str | None = None,
    session_id: str | None = None,
) -> None:
    duration = max(0.0, float(duration_ms))
    finished_ms = int(finished_timestamp_ms or time.time() * 1000)
    started_ms = int(
        started_timestamp_ms
        if started_timestamp_ms is not None
        else finished_ms - duration
    )
    _monitor.emit("span", "span.completed", {
        "span_id": f"span_{uuid4().hex[:12]}",
        "parent_span_id": parent_span_id,
        "name": name,
        "category": category or name.partition(".")[0],
        "started_timestamp_ms": started_ms,
        "finished_timestamp_ms": finished_ms,
        "duration_ms": round(duration, 3),
        "blocking": bool(blocking),
        "status": status,
        "attributes": attributes or {},
    }, interaction_id=interaction_id, source=source, session_id=session_id)


def record_state(state: dict[str, Any], *, reason: str) -> str:
    state_id = f"state_{uuid4().hex[:12]}"
    _monitor.emit("state", "state.snapshot", {
        "state_id": state_id,
        "snapshot_reason": reason,
        "state": state,
    })
    return state_id


def record_summary(payload: dict[str, Any]) -> None:
    _monitor.emit("summary", "summary.recorded", payload, interaction_id="")


def record_llm_call(
    *,
    purpose: str,
    messages: list[Any],
    response_text: str,
    tool_calls: Any,
    provider: str,
    model: str,
    latency_ms: float,
    usage: dict[str, Any],
    ok: bool,
    error: str,
    summary_id: str = "",
    context_manifest: dict[str, Any] | None = None,
    component: str = "",
    tag: str = "",
) -> str:
    call_id = f"llm_{uuid4().hex[:12]}"
    llm_round = 1 if purpose == "context_summary" else next_llm_round()
    payload = {
        "call_id": call_id,
        "purpose": purpose,
        "component": component,
        "tag": tag,
        "summary_id": summary_id,
        "round": llm_round,
        "provider": provider,
        "model": model,
        "duration_ms": round(latency_ms, 3),
        "usage": usage,
        "status": "completed" if ok else "error",
        "response_text": response_text,
        "error": error,
        "context_manifest": context_manifest or {},
    }
    _monitor.emit(
        "llm_call",
        "llm_call.completed" if ok else "llm_call.error",
        payload,
        interaction_id="" if purpose == "context_summary" else None,
        artifact={
            "call_id": call_id,
            "purpose": purpose,
            "component": component,
            "tag": tag,
            "messages": list(messages),
            "response_text": response_text,
            "tool_calls": tool_calls,
        },
    )
    return call_id


def _usage_cache_attributes(usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Project provider KV-cache counters onto spans for waterfall tooltips."""
    data = dict(usage or {})
    hit = data.get("prompt_cache_hit_tokens")
    miss = data.get("prompt_cache_miss_tokens")
    details = data.get("prompt_tokens_details")
    if hit is None and isinstance(details, dict):
        hit = details.get("cached_tokens")
        if hit is not None and data.get("prompt_tokens") is not None:
            miss = max(0, data["prompt_tokens"] - hit)
    attributes: dict[str, Any] = {}
    if hit is not None:
        attributes["prompt_cache_hit_tokens"] = hit
    if miss is not None:
        attributes["prompt_cache_miss_tokens"] = miss
    return attributes


def record_llm_observation(
    *,
    component: str,
    tag: str,
    purpose: str,
    messages: list[Any],
    response_text: str,
    tool_calls: Any,
    reasoning_text: str,
    provider: str,
    model: str,
    latency_ms: float,
    usage: Mapping[str, Any] | None,
    ok: bool,
    error: str,
    summary_id: str = "",
    context_manifest: dict[str, Any] | None = None,
    span_name: str = "",
    span_blocking: bool = True,
    span_attributes: dict[str, Any] | None = None,
    legacy_event: str = "",
    legacy_payload: dict[str, Any] | None = None,
) -> str:
    """Project one LLM completion to event, compressed artifact and span."""
    _ = reasoning_text
    if legacy_event:
        try:
            from .observer import emit_event as dispatch_event

            dispatch_event("llm", legacy_event, legacy_payload or {})
        except Exception:
            pass
    try:
        call_id = record_llm_call(
            purpose=purpose,
            summary_id=summary_id,
            messages=messages,
            response_text=response_text,
            tool_calls=tool_calls,
            provider=provider,
            model=model,
            latency_ms=latency_ms,
            usage=dict(usage or {}),
            ok=ok,
            error=error,
            context_manifest=context_manifest,
            component=component,
            tag=tag,
        )
        if span_name:
            span_attributes = dict(span_attributes or {})
            span_attributes.update(_usage_cache_attributes(usage))
            record_span(
                span_name,
                latency_ms,
                blocking=span_blocking,
                status="completed" if ok else "error",
                attributes=span_attributes,
            )
        return call_id
    except Exception:
        return ""
