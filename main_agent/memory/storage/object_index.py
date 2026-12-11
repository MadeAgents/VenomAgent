# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Rebuildable scalar projection; complete records remain in Milvus."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import sqlite3
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event, RLock, local

from main_agent.memory.storage.objects import ObjectStoreUnavailable
from main_agent.memory.objects.model import observation_location, snapshot_time


def canonical_json(record):
    return json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(record):
    return hashlib.sha256(canonical_json(record).encode()).hexdigest()


def scalar_row(record):
    location = observation_location(record)
    pose = location.get("observer_pose") or location.get("pose") or {}
    try:
        x, y = float(pose["x_m"]), float(pose["y_m"])
        valid = location.get("valid") is True and math.isfinite(x) and math.isfinite(y)
    except (KeyError, ValueError, TypeError):
        x, y, valid = 0.0, 0.0, False
    return dict(id=record.id, session_id=record.source["session_id"], timestamp_ms=snapshot_time(record),
                last_seen_at_ms=record.last_seen_at_ms or 0, revision=record.revision,
                seen_session_id=(record.last_observation or {}).get("session_id", ""),
                content_hash=content_hash(record), location_text_folded=(record.location_text or "").lower(),
                has_capture_location=valid, map_id=str(location.get("map_id") or ""),
                coordinate_frame=str(location.get("coordinate_frame") or ""),
                observer_x_m=x if valid else 0.0, observer_y_m=y if valid else 0.0)


FIELDS = ("id", "session_id", "timestamp_ms", "content_hash", "location_text_folded",
          "has_capture_location", "map_id", "coordinate_frame", "observer_x_m", "observer_y_m",
          "last_seen_at_ms", "seen_session_id", "revision")


class RecentObjectIndex:
    def __init__(self, path, scope, *, timeout=5.0, max_pending=8):
        self.path, self.scope = Path(path), scope
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._timeout = timeout
        self._local = local()
        self._generation = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="object-index")
        self._jobs = {}
        self._max_pending = max_pending
        self._accepting = True
        self._connection = sqlite3.connect(self.path, timeout=5, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA synchronous=FULL")
        self._closed = False
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS object_index (
                    scope TEXT NOT NULL, id TEXT NOT NULL, session_id TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL, content_hash TEXT NOT NULL,
                    location_text_folded TEXT NOT NULL, has_capture_location INTEGER NOT NULL,
                    map_id TEXT NOT NULL, coordinate_frame TEXT NOT NULL,
                    observer_x_m REAL NOT NULL, observer_y_m REAL NOT NULL,
                    PRIMARY KEY(scope,id));
                CREATE INDEX IF NOT EXISTS object_recent ON object_index(scope,timestamp_ms DESC,id ASC);
                CREATE INDEX IF NOT EXISTS object_session ON object_index(scope,session_id,timestamp_ms DESC,id ASC);
                CREATE TABLE IF NOT EXISTS object_index_state (scope TEXT PRIMARY KEY, complete INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS object_pending (
                    scope TEXT NOT NULL, id TEXT NOT NULL, content_hash TEXT NOT NULL, PRIMARY KEY(scope,id));
            """)
            # This index is disposable; a new schema scope forces a full rebuild.
            for table, additions in {
                "object_index": {"last_seen_at_ms": "INTEGER NOT NULL DEFAULT 0",
                                 "seen_session_id": "TEXT NOT NULL DEFAULT ''", "revision": "INTEGER NOT NULL DEFAULT 1"},
                "object_pending": {"previous_hash": "TEXT"},
            }.items():
                columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                for name, kind in additions.items():
                    if name not in columns:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
            db.execute("CREATE INDEX IF NOT EXISTS object_seen_order ON object_index(scope,seen_session_id,last_seen_at_ms DESC,id ASC)")
            db.execute("DROP INDEX IF EXISTS object_seen")
            db.execute("CREATE INDEX IF NOT EXISTS object_position ON object_index"
                       "(scope,map_id,coordinate_frame,observer_x_m,observer_y_m) WHERE has_capture_location=1")
            db.execute("DROP INDEX IF EXISTS object_map")

    @contextmanager
    def _db(self, timeout=None):
        deadline = min(time.monotonic() + (self._timeout if timeout is None else timeout),
                       getattr(self._local, "deadline", float("inf")))
        if not self._lock.acquire(timeout=max(0, deadline-time.monotonic())):
            raise ObjectStoreUnavailable("object index lock deadline exceeded")
        try:
            self._check_deadline(deadline)
            if self._closed:
                raise RuntimeError("object index is closed")
            db = self._connection
            db.execute(f"PRAGMA busy_timeout={max(1, int((deadline-time.monotonic())*1000))}")
            db.set_progress_handler(lambda: int(self._expired(deadline)), 1000)
            try:
                with db:
                    yield db
                    self._check_deadline(deadline)
            except sqlite3.OperationalError as exc:
                raise ObjectStoreUnavailable("object index operation failed or exceeded its deadline") from exc
            finally:
                db.set_progress_handler(None, 0)
        finally:
            self._lock.release()

    def _expired(self, deadline):
        cancelled = getattr(self._local, "cancelled", None)
        return time.monotonic() >= deadline or (cancelled is not None and cancelled.is_set())

    def _check_deadline(self, deadline):
        if self._expired(deadline):
            raise ObjectStoreUnavailable("object index deadline exceeded")

    async def run(self, method, *args, timeout=None):
        """Bound queueing and execution without cancelling ownership of a thread."""
        if not self._accepting:
            raise ObjectStoreUnavailable("object index is closing")
        active = {f: event for f, event in self._jobs.items() if not f.done()}
        if len(active) >= self._max_pending or any(event.is_set() for event in active.values()):
            raise ObjectStoreUnavailable("object index worker is busy")
        budget = self._timeout if timeout is None else timeout
        deadline, cancelled = time.monotonic() + budget, Event()
        def execute():
            self._local.deadline, self._local.cancelled = deadline, cancelled
            try:
                self._check_deadline(deadline)
                return method(*args)
            finally:
                del self._local.deadline, self._local.cancelled
        future = asyncio.wrap_future(self._executor.submit(execute))
        self._jobs[future] = cancelled
        def finished(done):
            self._jobs.pop(done, None)
            if not done.cancelled():
                done.exception()
        future.add_done_callback(finished)
        try:
            done, _ = await asyncio.wait({future}, timeout=max(0, deadline-time.monotonic()))
            if not done:
                cancelled.set()
                raise ObjectStoreUnavailable("object index deadline exceeded")
            return future.result()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def aclose(self, timeout=1.0):
        if not self._accepting:
            return
        self._accepting = False
        for cancelled in self._jobs.values():
            cancelled.set()
        # Close on the same worker, after in-flight SQLite calls have returned.
        future = asyncio.wrap_future(self._executor.submit(self.close))
        future.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        self._executor.shutdown(wait=False)
        await asyncio.wait({future}, timeout=timeout)

    def close(self):
        self._accepting = False
        self._executor.shutdown(wait=False)
        if not self._lock.acquire(timeout=self._timeout):
            raise ObjectStoreUnavailable("object index close lock deadline exceeded")
        try:
            if not self._closed:
                self._closed = True
                self._connection.close()
        finally:
            self._lock.release()

    def complete(self):
        with self._db() as db:
            row = db.execute("SELECT complete FROM object_index_state WHERE scope=?", (self.scope,)).fetchone()
            return bool(row and row[0])

    def hashes(self, ids):
        result = {}
        with self._db() as db:
            for start in range(0, len(ids), 500):
                batch = ids[start:start+500]
                result.update(dict(db.execute("SELECT id,content_hash FROM object_index WHERE scope=? AND id IN ("
                                              + ",".join("?" for _ in batch) + ")", (self.scope, *batch))))
        return result

    def pending(self):
        with self._db() as db:
            return dict(db.execute("SELECT id,content_hash FROM object_pending WHERE scope=?", (self.scope,)))

    def prepare(self, rows):
        with self._db() as db:
            self._generation += 1
            db.executemany("INSERT INTO object_pending(scope,id,content_hash,previous_hash) VALUES (?,?,?,?) "
                           "ON CONFLICT(scope,id) DO UPDATE SET content_hash=excluded.content_hash,previous_hash=excluded.previous_hash",
                           [(self.scope, row["id"], row["content_hash"], row.get("previous_hash")) for row in rows])

    def previous_hashes(self):
        with self._db() as db:
            return dict(db.execute("SELECT id,previous_hash FROM object_pending WHERE scope=?", (self.scope,)))

    def _apply(self, db, rows):
        db.executemany("INSERT OR REPLACE INTO object_index (scope," + ",".join(FIELDS) + ") VALUES ("
                       + ",".join("?" for _ in range(len(FIELDS)+1)) + ")",
                       [(self.scope, *(row[key] for key in FIELDS)) for row in rows])

    def commit(self, rows):
        with self._db() as db:
            self._generation += 1
            self._apply(db, rows)
            db.executemany("DELETE FROM object_pending WHERE scope=? AND id=?",
                           [(self.scope, row["id"]) for row in rows])

    def rebuild(self, batches):
        # Stage remote batches outside the live connection's lock/transaction.
        # Spill to disk rather than retaining a full collection in RAM.
        deadline = min(time.monotonic()+120, getattr(self._local, "deadline", float("inf")))
        with self._db() as db:
            generation, scope = self._generation, self.scope
        with tempfile.SpooledTemporaryFile(max_size=8*1024*1024, mode="w+t", encoding="utf-8") as staged:
            for rows in batches:
                self._check_deadline(deadline)
                staged.write(json.dumps(rows, ensure_ascii=False) + "\n")
            self._check_deadline(deadline)
            staged.seek(0)
            with self._db(timeout=max(0, deadline-time.monotonic())) as db:
                if generation != self._generation or scope != self.scope:
                    raise ObjectStoreUnavailable("object index changed during rebuild")
                db.execute("DELETE FROM object_index WHERE scope=?", (self.scope,))
                for line in staged:
                    self._check_deadline(deadline)
                    self._apply(db, json.loads(line))
                db.execute("INSERT OR REPLACE INTO object_index_state VALUES (?,1)", (self.scope,))
                self._generation += 1

    def search(self, request, timeout=3.0):
        page = self.search_candidates(request, timeout)
        return [row["id"] for row in page["records"]], page["truncated"]

    def search_candidates(self, request, timeout=3.0):
        if request.limit <= 0 or not 0 <= request.start_ms < request.end_ms:
            raise ValueError("invalid object query")
        clock = "last_seen_at_ms" if request.visual_only else "timestamp_ms"
        clauses = ["scope=?", f"{clock}>=?", "timestamp_ms<?",
                   "NOT EXISTS (SELECT 1 FROM object_pending p WHERE p.scope=object_index.scope AND p.id=object_index.id)"]
        if request.visual_only:
            clauses.append("last_seen_at_ms>0")
        args = [self.scope, request.start_ms, request.end_ms]
        if request.session_id is not None:
            clauses.append(("seen_session_id" if request.visual_only else "session_id") + "=?")
            args.append(request.session_id)
        if request.location_text:
            clauses.append("instr(location_text_folded,?)>0")
            args.append(request.location_text.lower())
        point = request.coordinates
        if point is not None:
            x, y, radius = (float(point[k]) for k in ("x", "y", "radius_m"))
            if not all(math.isfinite(v) for v in (x, y, radius)) or radius <= 0:
                raise ValueError("invalid coordinates")
            clauses += ["has_capture_location=1", "map_id=?", "coordinate_frame=?",
                        "observer_x_m BETWEEN ? AND ?", "observer_y_m BETWEEN ? AND ?",
                        "((observer_x_m-?)*(observer_x_m-?)+(observer_y_m-?)*(observer_y_m-?))<=?"]
            args += [point["map_id"], point["coordinate_frame"], x-radius, x+radius, y-radius, y+radius,
                     x, x, y, y, radius*radius]
        with self._db(timeout=timeout) as db:
            try:
                # The time index can otherwise win despite a very selective position.
                source = "object_index INDEXED BY object_position" if point is not None else "object_index"
                rows = db.execute("SELECT id,timestamp_ms,last_seen_at_ms,revision,content_hash FROM " + source + " WHERE " + " AND ".join(clauses)
                                  + f" ORDER BY {clock} DESC,id ASC LIMIT ?", (*args, request.limit+1)).fetchall()
                incomplete = db.execute("SELECT 1 FROM object_pending WHERE scope=? LIMIT 1", (self.scope,)).fetchone() is not None
            except sqlite3.OperationalError as exc:
                raise ObjectStoreUnavailable("object scalar query exceeded its budget") from exc
            return {"records": [dict(row) for row in rows[:request.limit]],
                    "truncated": len(rows) > request.limit, "incomplete": incomplete}
