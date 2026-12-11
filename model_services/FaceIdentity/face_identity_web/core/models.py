# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any
from typing import Literal
from uuid import uuid4

import numpy as np

TrackState = Literal["UNKNOWN", "CANDIDATE", "CONFIRMED", "CONFLICT", "LOST"]


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


@dataclass
class FaceObservation:
    bbox: tuple[int, int, int, int]
    embedding: np.ndarray | None
    detection_score: float
    quality_score: float
    source_face: Any | None = None
    recognition_eligible: bool = True
    enrollment_eligible: bool = True
    enrollment_reject_reason: str = ""


@dataclass
class MatchResult:
    person_id: str | None
    display_name: str | None
    score: float
    strong: bool = False
    runner_up_score: float = 0.0


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    created_at: float
    last_seen_at: float
    generation: str = field(default_factory=lambda: uuid4().hex)
    paired_samples: deque = field(default_factory=lambda: deque(maxlen=20))
    quality_history: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    embedding_buffer: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=20))
    match_history: deque[MatchResult] = field(default_factory=lambda: deque(maxlen=8))
    candidate_identity: str | None = None
    candidate_name: str | None = None
    confirmed_identity: str | None = None
    confirmed_name: str | None = None
    identity_confidence: float = 0.0
    identity_reason: str = ""
    identity_conflict_with_track_id: int | None = None
    identity_vote_counts: dict[str, int] = field(default_factory=dict)
    identity_vote_hits: int = 0
    state: TrackState = "UNKNOWN"
    last_recognized_at: float = 0.0
    confirmed_at: float = 0.0
    last_identity_support_at: float = 0.0
    last_evidence_at: float = 0.0
    identity_misses: int = 0
    conflict_until: float = 0.0
    temporary_person_id: str | None = None
    best_face_image: bytes | None = None
    best_face_quality_score: float = 0.0

    def update_observation(self, observation: FaceObservation, now: float) -> None:
        self.bbox = observation.bbox
        self.last_seen_at = now
        self.quality_history.append(observation.quality_score)
        if observation.embedding is not None:
            self.add_embedding(observation.embedding)

    def add_embedding(self, embedding: np.ndarray) -> None:
        self.embedding_buffer.append(normalize_embedding(embedding))

    def update_best_face(self, image: bytes | None, quality_score: float) -> None:
        if not image:
            return
        if quality_score >= self.best_face_quality_score:
            self.best_face_image = image
            self.best_face_quality_score = quality_score

    def refresh_vote_counts(self) -> None:
        strong_matches = [
            item.person_id for item in self.match_history if item.person_id and item.strong
        ]
        counter = Counter(str(item) for item in strong_matches)
        self.identity_vote_counts = dict(counter)
        current_identity = self.confirmed_identity or self.candidate_identity
        self.identity_vote_hits = counter.get(current_identity, 0) if current_identity else 0

    @property
    def age(self) -> float:
        return max(0.0, self.last_seen_at - self.created_at)

    @property
    def best_identity(self) -> str | None:
        return self.confirmed_identity or self.candidate_identity or self.temporary_person_id

    @property
    def best_name(self) -> str:
        return self.confirmed_name or self.candidate_name or self.temporary_person_id or "Unknown"

    def latest_embedding(self) -> np.ndarray | None:
        if not self.embedding_buffer:
            return None
        return self.embedding_buffer[-1]

    def averaged_embedding(self) -> np.ndarray | None:
        if not self.embedding_buffer:
            return None
        return normalize_embedding(np.mean(np.stack(self.embedding_buffer), axis=0))

    def to_public_dict(self) -> dict:
        x1, y1, x2, y2 = self.bbox
        return {
            "track_id": self.track_id,
            "face_id": self.best_identity,
            "display_name": self.best_name,
            "state": self.state,
            "confidence": round(float(self.identity_confidence), 4),
            "identity_reason": self.identity_reason,
            "identity_conflict_with_track_id": self.identity_conflict_with_track_id,
            "identity_vote_counts": dict(self.identity_vote_counts),
            "identity_vote_hits": self.identity_vote_hits,
            "bbox": [x1, y1, x2, y2],
            "quality": round(float(self.quality_history[-1]), 2)
            if self.quality_history
            else 0.0,
            "sample_count": len(self.embedding_buffer),
            "age_seconds": round(self.age, 2),
            "last_seen_at": self.last_seen_at,
        }
