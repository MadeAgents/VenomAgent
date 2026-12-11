# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import numpy as np

from .models import MatchResult, normalize_embedding

_PERSON_ID_RE = re.compile(r"^person_(\d{4,})$")
_T = TypeVar("_T")


def _synchronized(method: Callable[..., _T]) -> Callable[..., _T]:
    @wraps(method)
    def wrapped(self: "IdentityStore", *args: Any, **kwargs: Any) -> _T:
        with self._lock:
            return method(self, *args, **kwargs)

    return cast(Callable[..., _T], wrapped)


class IdentityStore:
    def __init__(self, data_dir: Path, max_samples_per_identity: int = 20) -> None:
        self.data_dir = data_dir
        self.max_samples_per_identity = max_samples_per_identity
        self.sqlite_path = self.data_dir / "identities.sqlite"
        self.embeddings_path = self.data_dir / "embeddings.npy"
        self.meta_path = self.data_dir / "embedding_meta.json"
        self.faces_dir = self.data_dir / "faces"
        self._lock = threading.RLock()
        self.quality_gate = None

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.embeddings, self.embedding_meta = self._load_embeddings()
        self._init_store_meta()
        self._bootstrap_identity_sequence()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS identities (
                    person_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    name_source TEXT NOT NULL DEFAULT 'unknown',
                    is_temporary INTEGER NOT NULL DEFAULT 0,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    seen_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(identities)")}
            if "name_source" not in columns:
                conn.execute("ALTER TABLE identities ADD COLUMN name_source TEXT NOT NULL DEFAULT 'unknown'")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS identity_sequence (
                    name TEXT PRIMARY KEY, last_number INTEGER NOT NULL
                )
            """)
            conn.execute("CREATE TABLE IF NOT EXISTS store_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS identity_changes("
                "revision INTEGER PRIMARY KEY AUTOINCREMENT, payload TEXT NOT NULL)"
            )

    def _init_store_meta(self) -> None:
        """Give this gallery a stable id and load its change counter and name cache."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO store_meta VALUES (?,?)", ("store_id", uuid.uuid4().hex)
            )
            self.store_id = conn.execute(
                "SELECT value FROM store_meta WHERE key='store_id'"
            ).fetchone()[0]
        self._refresh_identity_cache()

    def _refresh_identity_cache(self) -> None:
        with self._lock, self._connect() as conn:
            self._display_names = {
                row["person_id"]: row["display_name"]
                for row in conn.execute("SELECT person_id, display_name FROM identities")
            }
            self.identity_revision = conn.execute(
                "SELECT COALESCE(MAX(revision),0) FROM identity_changes"
            ).fetchone()[0]

    def identity_fields(self, person_id: str | None) -> dict:
        """Fields every identity payload carries: current name, gallery id and change counter."""
        with self._lock:
            return {
                "display_name": self._display_names.get(str(person_id or "")) or "访客",
                "identity_revision": self.identity_revision,
                "identity_store_id": self.store_id,
            }

    def _load_embeddings(self) -> tuple[np.ndarray, list[dict]]:
        if self.embeddings_path.exists() and self.meta_path.exists():
            embeddings = np.load(self.embeddings_path).astype(np.float32)
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            for sample in meta:
                sample.setdefault('quality_status', 'legacy_unchecked')
            return embeddings, meta
        return np.empty((0, 512), dtype=np.float32), []

    def _bootstrap_identity_sequence(self) -> None:
        """Carry deleted legacy IDs into the non-reusable sequence."""
        max_number = 0
        with self._connect() as conn:
            rows = conn.execute("SELECT person_id FROM identities").fetchall()
            deleted = conn.execute(
                "SELECT payload FROM identity_changes WHERE payload LIKE '%deleted_person_id%'"
            ).fetchall()
            for row in rows:
                match = _PERSON_ID_RE.match(str(row["person_id"] or ""))
                if match:
                    max_number = max(max_number, int(match.group(1)))
            for row in deleted:
                try:
                    person_id = json.loads(row["payload"]).get("deleted_person_id", "")
                except (TypeError, ValueError):
                    continue
                match = _PERSON_ID_RE.match(str(person_id))
                if match:
                    max_number = max(max_number, int(match.group(1)))
            conn.execute("""
                INSERT INTO identity_sequence(name,last_number) VALUES('person',?)
                ON CONFLICT(name) DO UPDATE SET last_number=MAX(last_number,excluded.last_number)
            """, (max_number,))

    @_synchronized
    def _save_embeddings(self) -> None:
        token = uuid.uuid4().hex
        embeddings_tmp = self.data_dir / f".{self.embeddings_path.name}.{token}.tmp"
        meta_tmp = self.data_dir / f".{self.meta_path.name}.{token}.tmp"
        try:
            with embeddings_tmp.open("wb") as file:
                np.save(file, self.embeddings.astype(np.float32))
                file.flush()
                os.fsync(file.fileno())
            with meta_tmp.open("w", encoding="utf-8") as file:
                json.dump(self.embedding_meta, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(embeddings_tmp, self.embeddings_path)
            os.replace(meta_tmp, self.meta_path)
        finally:
            embeddings_tmp.unlink(missing_ok=True)
            meta_tmp.unlink(missing_ok=True)

    @_synchronized
    def _person_row(self, person_id: str) -> sqlite3.Row | None:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM identities WHERE person_id = ?",
                (person_id,),
            ).fetchone()

    @_synchronized
    def get_identity(self, person_id: str | None) -> dict | None:
        if not person_id:
            return None
        row = self._person_row(person_id)
        return {**dict(row), **self.identity_fields(person_id)} if row else None

    @_synchronized
    def list_identities(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT person_id, display_name, name_source, is_temporary, sample_count,
                       seen_count, created_at, updated_at
                FROM identities
                ORDER BY updated_at DESC
                """
            ).fetchall()
            return [{**dict(row), **self.identity_fields(row['person_id'])} for row in rows]

    @_synchronized
    def update_identity(self, person_id: str, *, display_name: str, name_source: str = "manual") -> dict:
        display_name = str(display_name or "").strip()
        if not display_name:
            raise ValueError("display_name 不能为空")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM identities WHERE person_id=?", (person_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"person_id={person_id} 不存在")
            conn.execute(
                "UPDATE identities SET display_name=?,name_source=?,updated_at=? WHERE person_id=?",
                (display_name, name_source, time.time(), person_id),
            )
            conn.execute(
                "INSERT INTO identity_changes(payload) VALUES (?)",
                (json.dumps({"person_id": person_id, "name": display_name, "name_source": name_source},
                            ensure_ascii=False),),
            )
        self._refresh_identity_cache()
        return self.get_identity(person_id)

    @_synchronized
    def delete_identity(self, person_id: str) -> dict:
        identity = self.get_identity(person_id)
        if identity is None:
            raise ValueError(f"person_id={person_id} 不存在")

        keep_indices = [
            index
            for index, meta in enumerate(self.embedding_meta)
            if str(meta.get("person_id") or "") != person_id
        ]
        if keep_indices:
            self.embeddings = self.embeddings[keep_indices].astype(np.float32)
            self.embedding_meta = [self.embedding_meta[index] for index in keep_indices]
        else:
            self.embeddings = np.empty((0, 512), dtype=np.float32)
            self.embedding_meta = []
        self._save_embeddings()

        with self._connect() as conn:
            conn.execute("DELETE FROM identities WHERE person_id = ?", (person_id,))
            conn.execute('INSERT INTO identity_changes(payload) VALUES (?)', (json.dumps({'deleted_person_id': person_id}),))
        self._refresh_identity_cache()
        person_dir = self.faces_dir / person_id
        if person_dir.exists():
            shutil.rmtree(person_dir)
        return identity

    @_synchronized
    def list_identity_samples(self, person_id: str) -> list[dict]:
        samples: list[dict] = []
        for meta in self.embedding_meta:
            if str(meta.get("person_id") or "") != person_id:
                continue
            sample = dict(meta)
            image_path = str(sample.get("image_path") or "")
            if image_path:
                sample["image_url"] = (
                    f"/api/v1/identities/{person_id}/samples/"
                    f"{sample.get('sample_id')}/image"
                )
            else:
                sample["image_url"] = ""
            samples.append(sample)
        return samples

    @_synchronized
    def sample_image_path(self, person_id: str, sample_id: str) -> Path:
        for meta in self.embedding_meta:
            if str(meta.get("person_id") or "") != person_id:
                continue
            if str(meta.get("sample_id") or "") != sample_id:
                continue
            image_path = str(meta.get("image_path") or "")
            if not image_path:
                break
            path = (self.data_dir / image_path).resolve()
            faces_root = self.faces_dir.resolve()
            if path == faces_root or faces_root not in path.parents:
                break
            if path.exists():
                return path
        raise ValueError(f"sample_id={sample_id} 没有关联图片")

    @_synchronized
    def next_person_id(self) -> str:
        max_number = 0
        with self._connect() as conn:
            rows = conn.execute("SELECT person_id FROM identities").fetchall()
            for row in rows:
                match = _PERSON_ID_RE.match(str(row["person_id"] or ""))
                if match:
                    max_number = max(max_number, int(match.group(1)))
            stored = conn.execute(
                "SELECT last_number FROM identity_sequence WHERE name='person'"
            ).fetchone()
            max_number = max(max_number, int(stored["last_number"]) if stored else 0)
            next_number = max_number + 1
            conn.execute("""
                INSERT INTO identity_sequence(name,last_number) VALUES('person',?)
                ON CONFLICT(name) DO UPDATE SET last_number=excluded.last_number
            """, (next_number,))
        return f"person_{next_number:04d}"

    def validate_person_id(self, person_id: str) -> None:
        if not _PERSON_ID_RE.match(person_id):
            raise ValueError("person_id 必须使用 person_0001 格式")

    @_synchronized
    def add_identity(
        self,
        display_name: str,
        embeddings: list[np.ndarray],
        *,
        person_id: str | None = None,
        is_temporary: bool = False,
        sample_images: list[bytes | None] | None = None,
    ) -> str:
        display_name = str(display_name or "").strip() or "访客"
        if self.quality_gate is not None:
            # The gate only polls background results here; no HTTP or waiting
            # while holding the store lock. It also protects append operations.
            embeddings, sample_images = self.quality_gate.filter_samples(
                embeddings, sample_images or [],
            )
        cleaned = [normalize_embedding(item) for item in embeddings if item is not None]
        if not cleaned:
            raise ValueError("至少需要 1 个有效人脸 embedding 才能建档")

        generated_person_id = not person_id and not is_temporary
        if person_id:
            if not is_temporary:
                self.validate_person_id(person_id)
        else:
            person_id = (
                f"person_temp_{uuid.uuid4().hex[:8]}"
                if is_temporary
                else self.next_person_id()
            )
        now = time.time()
        samples = cleaned[-self.max_samples_per_identity :]
        images = (sample_images or [])[-len(samples) :] if samples else []

        with self._connect() as conn:
            row = conn.execute(
                "SELECT sample_count FROM identities WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            if row:
                conn.execute(
                    """
                    UPDATE identities
                    SET display_name = ?, name_source = 'manual', is_temporary = ?, sample_count = sample_count + ?,
                        updated_at = ?
                    WHERE person_id = ?
                    """,
                    (display_name, int(is_temporary), len(samples), now, person_id),
                )
            else:
                if not is_temporary and not generated_person_id:
                    match = _PERSON_ID_RE.match(person_id)
                    number = int(match.group(1)) if match else 0
                    counter = conn.execute(
                        "SELECT last_number FROM identity_sequence WHERE name='person'"
                    ).fetchone()
                    if counter and number <= int(counter["last_number"]):
                        raise ValueError("已使用或删除的 person_id 不能重新分配")
                    conn.execute("""
                        INSERT INTO identity_sequence(name,last_number) VALUES('person',?)
                        ON CONFLICT(name) DO UPDATE SET last_number=excluded.last_number
                    """, (number,))
                conn.execute(
                    """
                    INSERT INTO identities (
                        person_id, display_name, name_source, is_temporary, sample_count,
                        seen_count, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        person_id,
                        display_name,
                        "temporary" if is_temporary else "manual",
                        int(is_temporary),
                        len(samples),
                        now,
                        now,
                    ),
                )

        start_index = len(self.embedding_meta)
        new_meta = []
        person_dir = self.faces_dir / person_id
        for index, _ in enumerate(samples):
            sample_id = f"{person_id}_{start_index + index}"
            image_path = ""
            image = images[index] if index < len(images) else None
            if image:
                person_dir.mkdir(parents=True, exist_ok=True)
                image_file = person_dir / f"{sample_id}.jpg"
                image_file.write_bytes(image)
                image_path = image_file.relative_to(self.data_dir).as_posix()
            new_meta.append(
                {
                    "person_id": person_id,
                    "sample_id": sample_id,
                    "created_at": now,
                    "image_path": image_path,
                    "quality_status": "passed" if self.quality_gate is not None else "local_only",
                    "quality_image_sha256": (
                        hashlib.sha256(image).hexdigest()
                        if self.quality_gate is not None and image else ""
                    ),
                }
            )
        sample_matrix = np.stack(samples).astype(np.float32)
        self.embeddings = (
            sample_matrix
            if self.embeddings.size == 0
            else np.vstack([self.embeddings, sample_matrix])
        )
        self.embedding_meta.extend(new_meta)
        self._save_embeddings()
        self._refresh_identity_cache()
        return person_id

    @_synchronized
    def mark_seen(self, person_id: str) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE identities
                SET seen_count = seen_count + 1, updated_at = ?
                WHERE person_id = ?
                """,
                (now, person_id),
            )

    @_synchronized
    def search(self, embedding: np.ndarray, weak_threshold: float) -> MatchResult:
        # The latency-sensitive path always searches the complete local gallery.
        if self.embeddings.size == 0:
            return MatchResult(None, None, 0.0, False)

        query = normalize_embedding(embedding).astype(np.float32)
        scores = self.embeddings @ query
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
        if best_score < weak_threshold:
            return MatchResult(None, None, best_score, False)

        person_id = self.embedding_meta[best_index]["person_id"]
        # Compete against a different person, not another sample of the winner.
        runner_up_score = max(
            (float(score) for score, meta in zip(scores, self.embedding_meta)
             if meta["person_id"] != person_id),
            default=0.0,
        )
        identity = self.get_identity(person_id)
        if not identity:
            return MatchResult(None, None, best_score, False)
        return MatchResult(
            person_id=person_id,
            display_name=identity["display_name"],
            score=best_score,
            strong=False,
            runner_up_score=runner_up_score,
        )
