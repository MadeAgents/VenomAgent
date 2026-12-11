# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
import warnings
from collections import deque

import numpy as np
import supervision as sv

from .config import FaceConfig
from .models import FaceObservation, Track


class FaceTracker:
    def __init__(self, config: FaceConfig) -> None:
        self.config = config
        self.tracks: dict[int, Track] = {}
        self._last_seen_track_ids: set[int] = set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self._byte_tracker = sv.ByteTrack(
                track_activation_threshold=config.bytetrack_track_thresh,
                lost_track_buffer=config.bytetrack_track_buffer,
                minimum_matching_threshold=config.bytetrack_match_thresh,
                frame_rate=int(config.bytetrack_frame_rate),
                minimum_consecutive_frames=config.bytetrack_min_consecutive_frames,
            )

    def predict(self, now: float | None = None) -> None:
        # Supervision's ByteTrack performs Kalman prediction internally on update.
        # Between detection ticks we keep drawing the most recent tracked bbox.
        _ = now

    def update(
        self,
        observations: list[FaceObservation],
        now: float | None = None,
    ) -> list[tuple[Track, FaceObservation]]:
        now = now or time.time()
        detections = self._to_detections(observations)
        tracked_detections = self._byte_tracker.update_with_detections(detections)
        seen_track_ids: set[int] = set()
        tracked_pairs: list[tuple[Track, FaceObservation]] = []
        tracker_ids = tracked_detections.tracker_id
        if tracker_ids is None:
            tracker_ids = np.asarray([], dtype=np.int32)

        for index, tracker_id in enumerate(tracker_ids):
            if tracker_id is None:
                continue
            track_id = int(tracker_id)
            observation_index = int(
                tracked_detections.data["observation_index"][index]
            )
            observation = observations[observation_index]
            bbox = self._bbox_from_xyxy(tracked_detections.xyxy[index])
            observation = FaceObservation(
                bbox=bbox,
                embedding=observation.embedding,
                detection_score=observation.detection_score,
                quality_score=observation.quality_score,
                source_face=observation.source_face,
                recognition_eligible=observation.recognition_eligible,
                enrollment_eligible=observation.enrollment_eligible,
                enrollment_reject_reason=observation.enrollment_reject_reason,
            )
            seen_track_ids.add(track_id)
            if track_id not in self.tracks:
                self.tracks[track_id] = Track(
                    track_id=track_id,
                    bbox=bbox,
                    created_at=now,
                    last_seen_at=now,
                    quality_history=deque(maxlen=20),
                    embedding_buffer=deque(maxlen=self.config.max_samples_per_identity),
                    match_history=deque(maxlen=self.config.match_history_size),
                )
            self._update_track(self.tracks[track_id], observation, now)
            tracked_pairs.append((self.tracks[track_id], observation))

        for track_id, track in list(self.tracks.items()):
            if track_id in seen_track_ids:
                continue
            lost_age = now - track.last_seen_at
            if lost_age > self.config.track_lost_timeout:
                track.state = "LOST"
            delete_after = max(
                self.config.track_lost_timeout * 2,
                self.config.reid_recent_lost_timeout,
            )
            if lost_age > delete_after:
                self.tracks.pop(track_id, None)
        self._last_seen_track_ids = seen_track_ids
        return tracked_pairs

    def active_tracks(self) -> list[Track]:
        return [track for track in self.tracks.values() if track.state != "LOST"]

    def _update_track(self, track: Track, observation: FaceObservation, now: float) -> None:
        track.update_observation(observation, now)
        if track.state == "LOST":
            if track.confirmed_identity:
                track.state = "CONFIRMED"
            elif track.candidate_identity:
                track.state = "CANDIDATE"
            else:
                track.state = "UNKNOWN"

    def _to_detections(self, observations: list[FaceObservation]) -> sv.Detections:
        if not observations:
            return sv.Detections.empty()
        xyxy = np.asarray([item.bbox for item in observations], dtype=np.float32)
        confidence = np.asarray(
            [item.detection_score for item in observations],
            dtype=np.float32,
        )
        class_id = np.zeros(len(observations), dtype=np.int32)
        observation_index = np.arange(len(observations), dtype=np.int32)
        return sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            data={"observation_index": observation_index},
        )

    def _bbox_from_xyxy(self, xyxy: np.ndarray) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = xyxy
        return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
