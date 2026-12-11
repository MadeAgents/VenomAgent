# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


IdentityStatus = Literal["confirmed", "candidate", "conflict", "unknown", "pending", "rejected", "error"]
FaceStatus = Literal["fresh", "tracked", "empty", "unavailable"]


class HealthResponse(BaseModel):
    ok: bool
    model_loaded: bool
    provider: str = "insightface"
    model_name: str
    store_ready: bool
    warmup: bool = False
    model_load_ms: float | None = None
    error: str | None = None


class ResolveFrameRequest(BaseModel):
    session_id: str = Field(default="venom-default", min_length=1, max_length=120)
    source_ts: int | None = None
    image: str = Field(..., min_length=1)
    max_faces: int = Field(default=5, ge=1, le=20)
    return_face_image: bool = True


class ResolvedFace(BaseModel):
    track_id: int
    person_id: str = ""
    track_generation: str = ""
    identity_revision: int = 0
    identity_store_id: str = ""
    display_name: str = ""
    identity_status: IdentityStatus
    identity_reason: str
    identity_conflict_with_track_id: int | None = None
    identity_vote_counts: dict[str, int] = Field(default_factory=dict)
    identity_vote_hits: int = 0
    identity_misses: int = 0
    identity_evidence_age_ms: int | None = None
    candidate_hits: int = 0
    confirm_hits: int = 0
    confidence: float = 0.0
    bbox: list[int] = Field(default_factory=list)
    quality_score: float = 0.0
    detection_score: float = 0.0
    face_image: str = ""
    best_face_image: str = ""
    best_face_quality_score: float = 0.0
    track_age: float = 0.0
    recognition_sample_count: int = 0
    registration_sample_count: int = 0
    enrollment_eligible: bool = False
    enrollment_reject_reason: str = ""
    face_status: FaceStatus = "fresh"
    annotation_age_ms: int = 0


class ResolveFrameResponse(BaseModel):
    ok: bool
    session_id: str
    source_ts: int | None = None
    faces: list[ResolvedFace] = Field(default_factory=list)
    face_status: FaceStatus = "empty"
    annotation_age_ms: int = 0
    timings: dict[str, Any] = Field(default_factory=dict)


class RegisterIdentityRequest(BaseModel):
    session_id: str = Field(default="venom-default", min_length=1, max_length=120)
    track_id: int | None = Field(default=None, ge=1)
    person_id: str | None = None
    display_name: str = Field(..., min_length=1, max_length=80)
    images: list[str] = Field(default_factory=list)


class RegisterIdentityResponse(BaseModel):
    ok: bool
    person_id: str
    display_name: str
    sample_count: int = 0


class UpdateIdentityRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=80)
    name_source: Literal["manual", "agent_inferred"] = "manual"


class IdentityResponse(BaseModel):
    ok: bool
    identity: dict
