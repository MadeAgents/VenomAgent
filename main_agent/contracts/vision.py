# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class VisualFaceInput(BaseModel):
    """Face annotation rendered on and attached to a visual frame."""

    bbox: list[float] = Field(default_factory=list)
    original_bbox: list[float] = Field(default_factory=list)
    person_id: str = ""
    track_generation: str = ""
    identity_revision: int = 0
    identity_store_id: str = ""
    display_name: str = ""
    track_id: Optional[int] = None
    identity_status: str = ""
    identity_reason: str = ""
    confidence: Optional[float] = None
    quality_score: Optional[float] = None
    detection_score: Optional[float] = None
    face_status: str = "fresh"
    annotation_age_ms: int = 0


class VisualFrameInput(BaseModel):
    """One immutable capture; version 3 carries original pixels and render geometry.

    ``bbox`` uses resized coordinates; ``original_bbox`` uses original pixels.
    Older versions retain their already-packaged image fields.
    """

    source_ts: int = 0
    offset_ms: int = 0
    image_data_url: str = ""
    image_uuid: str = ""
    annotated_image_data_url: str = ""
    annotated_image_uuid: str = ""
    annotation_version: int = 0
    original_size: list[int] = Field(default_factory=list)
    resized_size: list[int] = Field(default_factory=list)
    jpeg_quality: int = 85
    face_status: str = "empty"
    annotation_age_ms: int = 0
    faces: list[VisualFaceInput] = Field(default_factory=list)
