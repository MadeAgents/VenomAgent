# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Generate visual change events without suppressing the continuous frame stream.

Every frame sent to Brain costs image tokens in a fixed context window, so a
static scene otherwise spends the whole image budget on redundant pictures.
A frame counts as changed when a local region of its downsampled color
signature stands out from the rest (block contrast), the whole signature
steps at once (lighting/exposure jump), the set of currently-detected people
changes. The perception plane also emits a fixed one-second visual refresh.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from main_agent.perception.config import BrainImageDedupConfig


# Signature pixels per change-detection block. The block grid grows with the
# signature size, keeping the minimum visible event area constant in
# signature terms.
_BLOCK_PX = 4


@dataclass(frozen=True)
class FrameChangeDecision:
    publish: bool
    reason: str
    # Global mean component of the signature diff (0..1).
    change_ratio: float
    # Local contrast component: the hottest block minus the block mean (0..1).
    contrast: float = 0.0
    # Independent of identity/forced publication; None means no pixel comparison.
    visual_content_changed: bool | None = None


@dataclass
class _SourceState:
    signature: np.ndarray
    timestamp_ms: int
    identity: tuple[str, ...]


class BrainImageChangeFilter:
    """Decide whether a visual event is needed; sampling and buffer admission are independent."""

    def __init__(self, config: BrainImageDedupConfig | None = None) -> None:
        self._config = config or BrainImageDedupConfig()
        self._states: dict[str, _SourceState] = {}

    def evaluate(
        self,
        image: np.ndarray | None,
        *,
        source_key: str,
        timestamp_ms: int,
        annotation: dict[str, Any] | None = None,
        force_reason: str = "",
    ) -> FrameChangeDecision:
        force_reason = str(force_reason or "").strip()
        if not self._config.enabled:
            return FrameChangeDecision(
                True, force_reason or "dedup_disabled", 1.0, 1.0,
                visual_content_changed=None
            )
        signature = self._signature(image)
        if signature is None:
            return FrameChangeDecision(
                True, force_reason or "signature_unavailable", 1.0, 1.0,
                visual_content_changed=None
            )
        key = source_key or "default"
        identity = face_identity_signature(annotation)
        previous = self._states.get(key)
        if previous is None:
            self._remember(key, signature, timestamp_ms, identity)
            return FrameChangeDecision(
                True, force_reason or "first_frame", 1.0, 0.0,
                visual_content_changed=True
            )
        global_diff, contrast = _change_components(signature, previous.signature)
        visual_content_changed = (
            contrast >= self._config.contrast_threshold
            or global_diff >= self._config.global_step_ratio
        )
        reason = force_reason
        if not reason:
            if identity != previous.identity:
                reason = "identity_changed"
            elif contrast >= self._config.contrast_threshold:
                reason = "scene_changed"
            elif global_diff >= self._config.global_step_ratio:
                reason = "global_step"
        if not reason:
            return FrameChangeDecision(
                False, "unchanged", global_diff, contrast, visual_content_changed=False
            )
        self._remember(key, signature, timestamp_ms, identity)
        return FrameChangeDecision(
            True, reason, global_diff, contrast,
            visual_content_changed=visual_content_changed,
        )

    def peek_content_changed(
        self,
        image: np.ndarray | None,
        *,
        source_key: str,
    ) -> bool | None:
        """Read-only visual-content check against the baseline; never mutates state."""
        if not self._config.enabled:
            return None
        signature = self._signature(image)
        if signature is None:
            return None
        previous = self._states.get(source_key or "default")
        if previous is None:
            return None
        global_diff, contrast = _change_components(signature, previous.signature)
        return (
            contrast >= self._config.contrast_threshold
            or global_diff >= self._config.global_step_ratio
        )

    def _remember(
        self,
        key: str,
        signature: np.ndarray,
        timestamp_ms: int,
        identity: tuple[str, ...],
    ) -> None:
        self._states[key] = _SourceState(
            signature=signature,
            timestamp_ms=int(timestamp_ms),
            identity=identity,
        )

    def _signature(self, image: np.ndarray | None) -> np.ndarray | None:
        if image is None or getattr(image, "size", 0) == 0:
            return None
        # Full color signature: a hue swap can leave luma untouched, so the
        # channels are diffed as-is instead of collapsing to grayscale.
        return _downscale(image, self._config.signature_size).astype(np.int16)


def _change_components(
    current: np.ndarray,
    previous: np.ndarray,
) -> tuple[float, float]:
    """(global mean diff, local contrast) over the signature's block grid.

    The global component answers "did the whole picture step"; the contrast
    component answers "does any one region stand out from the rest" — a small
    local event survives the downscale as one hot block instead of being
    averaged away, while a uniform drift leaves every block equal and reads
    as zero contrast.
    """

    diff = np.abs(current - previous)
    side = (diff.shape[0] // _BLOCK_PX) * _BLOCK_PX
    blocks = side // _BLOCK_PX
    block_means = diff[:side, :side].reshape(
        blocks, _BLOCK_PX, blocks, _BLOCK_PX, 3
    ).mean(axis=(1, 3, 4))
    global_diff = float(block_means.mean()) / 255.0
    contrast = float(block_means.max() - block_means.mean()) / 255.0
    return global_diff, contrast


def _downscale(image: np.ndarray, side: int) -> np.ndarray:
    """Integer area-halve toward the target, then bilinear the last stretch.

    INTER_AREA with an integer divisor keeps true area averaging (no aliasing
    lottery) at a fraction of the general-path cost, and the final
    INTER_LINEAR step rides on an already band-limited image, so the whole
    two-stage path costs a few times less than one direct INTER_AREA to the
    same size.
    """

    height, width = image.shape[:2]
    while (
        width // 2 >= side
        and height // 2 >= side
        and width % 2 == 0
        and height % 2 == 0
    ):
        width //= 2
        height //= 2
    if (height, width) != image.shape[:2]:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    if (height, width) != (side, side):
        image = cv2.resize(image, (side, side), interpolation=cv2.INTER_LINEAR)
    return image


def face_identity_signature(annotation: dict[str, Any] | None) -> tuple[str, ...]:
    """Visible identity changes, excluding per-frame scores and vote counts."""
    faces = annotation.get("faces") if isinstance(annotation, dict) else None
    if not isinstance(faces, list):
        return ()
    labels = set()
    for face in faces:
        if not isinstance(face, dict):
            continue
        # Only faces detected in this frame count as presence. The identity
        # service carries lost tracks for a short hold window
        # (face_status="tracked" with growing annotation_age_ms); counting a
        # carried ghost would keep a departed person in the set until the
        # hold expires instead of the moment they leave the frame.
        if str(face.get("face_status") or "fresh") == "tracked":
            continue
        labels.add(json.dumps([
            str(face.get("track_generation") or f"track:{face.get('track_id')}"),
            str(face.get("identity_store_id") or ""),
            str(face.get("person_id") or ""),
            str(face.get("display_name") or ""),
            str(face.get("identity_status") or ""),
        ], ensure_ascii=False))
    return tuple(sorted(labels))
