# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import base64
import threading
import time
from collections import Counter
from dataclasses import dataclass
from uuid import uuid4

import cv2
import numpy as np

from .config import FaceConfig
from .models import FaceObservation, Track, normalize_embedding
from .storage import IdentityStore
from .tracker import FaceTracker
from .image_quality import ImageQualityError, ImageQualityGate, QualityDecision


def _registration_blur_score(face_gray: np.ndarray) -> float:
    """Measure the useful central face, excluding hair/background edge noise."""
    if face_gray.size == 0:
        return 0.0
    height, width = face_gray.shape[:2]
    x_pad = int(round(width * 0.12))
    y_pad = int(round(height * 0.18))
    center = face_gray[y_pad : height - y_pad, x_pad : width - x_pad]
    if center.size == 0:
        center = face_gray
    return float(cv2.Laplacian(center, cv2.CV_64F).var())


def _registration_eligibility(frame_shape, bbox, kps, blur_score, config):
    """Cheap conservative front-face gate; used only when collecting gallery samples."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    face_width = x2 - x1
    if face_width < config.registration_min_face_width:
        return False, "registration_face_too_small"
    if blur_score < config.registration_blur_threshold:
        return False, "registration_face_blurry"
    if x1 <= 1 or y1 <= 1 or x2 >= width - 2 or y2 >= height - 2:
        return False, "registration_face_truncated"
    points = np.asarray(kps, dtype=np.float32) if kps is not None else np.empty((0, 2))
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return False, "registration_landmarks_missing"
    left_eye, right_eye, nose, left_mouth, right_mouth = points
    eye_dx = abs(float(right_eye[0] - left_eye[0]))
    if eye_dx / max(1.0, face_width) < config.registration_min_eye_width_ratio:
        return False, "registration_side_face"
    roll = abs(float(np.degrees(np.arctan2(
        right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]
    ))))
    roll = min(roll, abs(180.0 - roll))
    if roll > config.registration_max_roll_deg:
        return False, "registration_head_tilted"

    def symmetry(left_x, center_x, right_x):
        left = float(center_x - left_x)
        right = float(right_x - center_x)
        if left <= 0 or right <= 0:
            return 0.0
        return min(left, right) / max(left, right)

    eye_symmetry = symmetry(left_eye[0], nose[0], right_eye[0])
    mouth_symmetry = symmetry(left_mouth[0], nose[0], right_mouth[0])
    if min(eye_symmetry, mouth_symmetry) < config.registration_min_landmark_symmetry:
        return False, "registration_side_face"
    return True, ""


@dataclass
class FaceSessionState:
    tracker: FaceTracker
    last_seen_at: float


class InsightFaceEngine:
    def __init__(self, config: FaceConfig) -> None:
        try:
            from insightface.app import FaceAnalysis
            from insightface.app.common import Face
            from insightface.utils import face_align
            import onnxruntime
        except ImportError as exc:
            raise RuntimeError(
                "缺少人脸识别依赖，请先运行 uv sync --python 3.12 --extra face-identity"
            ) from exc

        self.config = config
        self._face_cls = Face
        self._face_align = face_align
        available_providers = onnxruntime.get_available_providers()
        if config.insightface_provider not in available_providers:
            raise RuntimeError(
                f"请求的 ONNX Runtime provider {config.insightface_provider} 不可用；"
                f"当前可用 provider：{available_providers}。"
                "GPU 模式需要安装 onnxruntime-gpu，并确保 CUDA/cuDNN 可用"
            )
        try:
            self.app = FaceAnalysis(
                name=config.model_name,
                root=str(config.model_root),
                providers=[config.insightface_provider],
            )
            self.app.prepare(
                ctx_id=config.insightface_ctx_id,
                det_size=(config.det_size, config.det_size),
            )
            self.recognition_model = self.app.models.get("recognition")
            if self.recognition_model is None:
                raise RuntimeError("InsightFace 模型包中缺少 recognition 模型")
        except Exception as exc:
            model_dir = config.model_root / "models" / config.model_name
            raise RuntimeError(
                "InsightFace 模型加载失败。首次启动需要模型文件，当前环境下载官方模型时失败。"
                f"请将官方 {config.model_name} 模型解压到 {model_dir} 后重试；"
                f"原始错误：{exc}"
            ) from exc

    def detect(self, frame: np.ndarray) -> tuple[list[FaceObservation], dict[str, object]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        observations: list[FaceObservation] = []
        quality_debug: dict[str, object] = {
            "raw_faces": 0,
            "accepted_faces": 0,
            "reject_low_score": 0,
            "reject_small_face": 0,
            "reject_blur": 0,
            "registration_accepted_faces": 0,
            "registration_reject_reasons": {},
            "face_quality_details": [],
        }
        bboxes, kpss = self.app.det_model.detect(frame, max_num=0, metric="default")
        quality_debug["raw_faces"] = int(bboxes.shape[0])
        if bboxes.shape[0] == 0:
            return observations, quality_debug

        for index in range(bboxes.shape[0]):
            bbox = bboxes[index, 0:4]
            detection_score = float(bboxes[index, 4])
            kps = kpss[index] if kpss is not None else None
            face = self._face_cls(bbox=bbox, kps=kps, det_score=detection_score)
            x1, y1, x2, y2 = [int(value) for value in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1] - 1, x2)
            y2 = min(frame.shape[0] - 1, y2)
            width = x2 - x1
            detail = {
                "index": index,
                "score": round(detection_score, 4),
                "bbox": [x1, y1, x2, y2],
                "width": width,
                "blur": 0.0,
                "accepted": False,
                "reject_reason": "",
            }
            if detection_score < self.config.min_detection_score:
                detail["reject_reason"] = "low_score"
                quality_debug["reject_low_score"] = int(quality_debug["reject_low_score"]) + 1
                quality_debug["face_quality_details"].append(detail)
                continue
            if width <= 0 or y2 <= y1:
                continue
            recognition_eligible = width >= self.config.min_face_width
            if not recognition_eligible:
                detail["reject_reason"] = "small_face"
                quality_debug["reject_small_face"] = int(quality_debug["reject_small_face"]) + 1

            face_gray = gray[y1:y2, x1:x2]
            blur_score = (
                float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
                if face_gray.size
                else 0.0
            )
            registration_blur_score = _registration_blur_score(face_gray)
            detail["blur"] = round(blur_score, 2)
            detail["registration_blur"] = round(registration_blur_score, 2)
            if blur_score < self.config.blur_threshold:
                recognition_eligible = False
                detail["reject_reason"] = "blur"
                quality_debug["reject_blur"] = int(quality_debug["reject_blur"]) + 1

            quality_score = detection_score * 100 + min(registration_blur_score / 10, 50)
            enrollment_eligible, enrollment_reason = _registration_eligibility(
                frame.shape, (x1, y1, x2, y2), kps,
                registration_blur_score, self.config,
            )
            detail["enrollment_eligible"] = enrollment_eligible
            detail["enrollment_reject_reason"] = enrollment_reason
            if enrollment_eligible:
                quality_debug["registration_accepted_faces"] = int(
                    quality_debug["registration_accepted_faces"]
                ) + 1
            else:
                reasons = quality_debug["registration_reject_reasons"]
                reasons[enrollment_reason] = int(reasons.get(enrollment_reason, 0)) + 1
            detail["accepted"] = recognition_eligible
            detail["quality"] = round(quality_score, 2)
            quality_debug["accepted_faces"] = int(quality_debug["accepted_faces"]) + int(recognition_eligible)
            quality_debug["face_quality_details"].append(detail)
            observations.append(
                FaceObservation(
                    bbox=(x1, y1, x2, y2),
                    embedding=None,
                    detection_score=detection_score,
                    quality_score=quality_score,
                    source_face=face,
                    recognition_eligible=recognition_eligible,
                    enrollment_eligible=enrollment_eligible,
                    enrollment_reject_reason=enrollment_reason,
                )
            )
        return observations, quality_debug

    def extract_embedding(
        self,
        frame: np.ndarray,
        observation: FaceObservation,
    ) -> np.ndarray:
        return self.extract_embeddings([frame], [observation])[0]

    def extract_embeddings(
        self,
        frames: list[np.ndarray],
        observations: list[FaceObservation],
    ) -> list[np.ndarray]:
        if len(frames) != len(observations):
            raise ValueError("frames and observations must have the same length")
        if not frames:
            return []

        aligned_faces: list[np.ndarray] = []
        input_size = int(self.recognition_model.input_size[0])
        for frame, observation in zip(frames, observations, strict=True):
            face = observation.source_face
            if face is None:
                face = self._face_cls(
                    bbox=np.asarray(observation.bbox, dtype=np.float32),
                    kps=None,
                    det_score=observation.detection_score,
                )
            aligned_faces.append(
                self._face_align.norm_crop(
                    frame,
                    landmark=face.kps,
                    image_size=input_size,
                )
            )

        embeddings = np.asarray(
            self.recognition_model.get_feat(aligned_faces),
            dtype=np.float32,
        )
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape[0] != len(observations):
            raise RuntimeError(
                "recognition batch size mismatch: "
                f"expected={len(observations)} actual={embeddings.shape[0]}"
            )
        return [embedding for embedding in embeddings]


class RealtimeFaceService:
    def __init__(self, config: FaceConfig | None = None) -> None:
        self.config = config or FaceConfig()
        self.store = IdentityStore(
            self.config.data_dir,
            max_samples_per_identity=self.config.max_samples_per_identity,
        )
        self.tracker = FaceTracker(self.config)
        self.engine: InsightFaceEngine | None = None
        self.capture: cv2.VideoCapture | None = None
        self.camera_thread: threading.Thread | None = None
        self.detection_thread: threading.Thread | None = None
        self.recognition_thread: threading.Thread | None = None
        self.render_thread: threading.Thread | None = None
        self.running = False
        self.error: str | None = None
        self._lock = threading.RLock()
        self._frame_lock = threading.RLock()
        self._tracker_lock = threading.RLock()
        self._recognition_condition = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._recognition_queue: list[tuple[np.ndarray, Track, FaceObservation, float, str]] = []
        self._timing_latest: dict[str, float | int | bool] = {}
        self._timing_totals: dict[str, float] = {}
        self._timing_counts: dict[str, int] = {}
        self._timing_last_log_at = time.monotonic()
        self._sessions: dict[str, FaceSessionState] = {}
        self._session_lock = threading.RLock()
        self._quality_client = None
        if self.config.image_quality_backend != "inspireface":
            raise ValueError("IMAGE_QUALITY_BACKEND must be inspireface")
        if self.config.image_quality_enabled:
            self.store.quality_gate = ImageQualityGate(
                self._check_image_quality,
                workers=1,
                capacity=self.config.image_quality_capacity,
            )

    def start_quality_checks(self) -> None:
        if self.config.image_quality_enabled and self._quality_client is None:
            from .inspire_quality import InspireQualityClient
            self._quality_client = InspireQualityClient(
                self.config.inspireface_model_path,
                threshold=self.config.inspireface_quality_threshold,
                timeout=self.config.image_quality_timeout_sec,
            )

    def _check_image_quality(self, image):
        if self._quality_client is None:
            return QualityDecision(False, "quality_backend_unavailable", True)
        return self._quality_client.check_image(image)

    def close_quality_checks(self):
        if self.store.quality_gate is not None:
            self.store.quality_gate.close()
        if self._quality_client is not None:
            self._quality_client.close()

    def quality_status(self):
        gate = self.store.quality_gate
        return {"enabled": gate is not None,
                "backend": self.config.image_quality_backend,
                "backend_reason": getattr(self._quality_client, "reason", None),
                "quality_threshold": self.config.inspireface_quality_threshold,
                **(gate.snapshot() if gate is not None else {})}

    def _approved_samples(self, embeddings, images, *, minimum=1, manual=False):
        gate = self.store.quality_gate
        if gate is None:
            return embeddings, images
        return gate.filter_samples(
            embeddings, images, minimum=minimum,
            wait_sec=self.config.image_quality_manual_wait_sec if manual else 0,
        )

    def ensure_engine_loaded(self) -> None:
        with self._lock:
            if self.engine is not None:
                return
            start = time.perf_counter()
            self.engine = InsightFaceEngine(self.config)
            self._record_timings(
                {"model_load_ms": (time.perf_counter() - start) * 1000},
                force_log=True,
            )

    def start(self, camera_index: int | None = None) -> None:
        with self._lock:
            if self.running:
                return
            self.error = None
            self.ensure_engine_loaded()

            index = self.config.camera_index if camera_index is None else camera_index
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
            capture.set(cv2.CAP_PROP_FPS, self.config.camera_fps)
            if not capture.isOpened():
                raise RuntimeError(f"无法打开摄像头 index={index}")

            self.capture = capture
            self.running = True
            self._recognition_queue.clear()
            self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
            self.detection_thread = threading.Thread(target=self._detection_loop, daemon=True)
            self.recognition_thread = threading.Thread(
                target=self._recognition_loop,
                daemon=True,
            )
            self.render_thread = threading.Thread(target=self._render_loop, daemon=True)
            self.camera_thread.start()
            self.detection_thread.start()
            self.recognition_thread.start()
            self.render_thread.start()

    def stop(self) -> None:
        with self._lock:
            self.running = False
        with self._recognition_condition:
            self._recognition_condition.notify_all()
        for thread in (
            self.camera_thread,
            self.detection_thread,
            self.recognition_thread,
            self.render_thread,
        ):
            if thread and thread.is_alive():
                thread.join(timeout=2)
        if self.capture:
            self.capture.release()
        self.capture = None

    def _camera_loop(self) -> None:
        assert self.capture is not None
        target_sleep = 1.0 / max(1.0, self.config.camera_fps)
        while self.running:
            started = time.perf_counter()
            ok, frame = self.capture.read()
            capture_ms = (time.perf_counter() - started) * 1000
            if not ok:
                self.error = "摄像头读取失败"
                time.sleep(0.1)
                continue
            with self._frame_lock:
                self._latest_frame = frame
            self._record_timings({"camera_loop_ms": capture_ms})
            elapsed = time.perf_counter() - started
            time.sleep(max(0.0, target_sleep - elapsed))

    def _detection_loop(self) -> None:
        target_sleep = 1.0 / max(1.0, self.config.detect_fps)
        while self.running:
            started = time.perf_counter()
            frame = self._copy_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
            timings = self._detect_and_update(frame, time.time())
            timings["detection_loop_ms"] = (time.perf_counter() - started) * 1000
            self._record_timings(timings)
            elapsed = time.perf_counter() - started
            time.sleep(max(0.0, target_sleep - elapsed))

    def _recognition_loop(self) -> None:
        while self.running:
            with self._recognition_condition:
                while self.running and not self._recognition_queue:
                    self._recognition_condition.wait(timeout=0.2)
                if not self.running:
                    return
                items = self._recognition_queue
                self._recognition_queue = []

            started = time.perf_counter()
            try:
                recognized, embedding_ms = self._recognize_tracks(items)
                self._record_timings(
                    {
                        "recognized_tracks": recognized,
                        "face_embedding_ms": embedding_ms,
                        "face_identity_ms": (time.perf_counter() - started) * 1000,
                    }
                )
            except Exception as exc:
                self.error = f"人脸特征提取失败：{exc}"
                self._record_timings(
                    {
                        "recognized_tracks": 0,
                        "face_embedding_ms": 0.0,
                        "face_identity_ms": (time.perf_counter() - started) * 1000,
                    }
                )

    def _render_loop(self) -> None:
        target_sleep = 1.0 / max(1.0, self.config.render_fps)
        while self.running:
            frame_started = time.perf_counter()
            frame = self._copy_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
            now = time.time()
            draw_started = time.perf_counter()
            annotated = self._draw_overlay(frame, now)
            draw_ms = (time.perf_counter() - draw_started) * 1000

            encode_started = time.perf_counter()
            ok, buffer = cv2.imencode(
                ".jpg",
                annotated,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality],
            )
            jpeg_ms = (time.perf_counter() - encode_started) * 1000
            if ok:
                with self._lock:
                    self._latest_jpeg = buffer.tobytes()
            with self._tracker_lock:
                active_tracks = len(self.tracker.active_tracks())
            render_ms = (time.perf_counter() - frame_started) * 1000
            self._record_timings(
                {
                    "render_loop_ms": render_ms,
                    "draw_overlay_ms": draw_ms,
                    "jpeg_encode_ms": jpeg_ms,
                    "active_tracks": active_tracks,
                }
            )
            elapsed = time.perf_counter() - frame_started
            time.sleep(max(0.0, target_sleep - elapsed))

    def _detect_and_update(self, frame: np.ndarray, now: float) -> dict[str, float | int]:
        if self.engine is None:
            return {}
        timings: dict[str, float | int] = {}
        try:
            detect_started = time.perf_counter()
            observations, quality_debug = self.engine.detect(frame)
            timings["insightface_detect_ms"] = (
                time.perf_counter() - detect_started
            ) * 1000
            timings.update(quality_debug)
            timings["detected_faces"] = len(observations)

            update_started = time.perf_counter()
            with self._tracker_lock:
                tracked_pairs = self.tracker.update(observations, now)
                for track, observation in tracked_pairs:
                    self._expire_identity(track, now)
                    if (observation.enrollment_eligible
                            and observation.quality_score >= track.best_face_quality_score):
                        track.update_best_face(
                            _registration_face_image_bytes(
                                frame, track.bbox, self.config.registration_crop_margin_ratio,
                            ),
                            observation.quality_score,
                        )
                self._apply_identity_conflicts([track for track, _ in tracked_pairs])
            timings["tracker_update_ms"] = (time.perf_counter() - update_started) * 1000
            timings["bytetrack_update_ms"] = timings["tracker_update_ms"]
            timings["tracked_detections"] = len(tracked_pairs)

            queued = self._queue_recognition(frame, tracked_pairs, now)
            timings["queued_recognition_tracks"] = queued
        except Exception as exc:  # Keep the stream alive and report the error in UI.
            self.error = str(exc)
        return timings

    def _queue_recognition(
        self,
        frame: np.ndarray,
        tracked_pairs: list[tuple[Track, FaceObservation]],
        now: float,
    ) -> int:
        queued: list[tuple[np.ndarray, Track, FaceObservation, float, str]] = []
        snapshot = None
        for track, observation in tracked_pairs:
            if not observation.recognition_eligible:
                continue
            if now - track.last_recognized_at < self.config.recognize_interval:
                continue
            track.last_recognized_at = now
            if snapshot is None:
                snapshot = frame.copy()
            queued.append((snapshot, track, observation, now, track.generation))
        if queued:
            with self._recognition_condition:
                # One pending request per track; replace superseded crops.
                pending = {item[1].track_id: item for item in self._recognition_queue}
                pending.update({item[1].track_id: item for item in queued})
                self._recognition_queue = list(pending.values())
                self._recognition_condition.notify()
        return len(queued)

    def _extract_embedding_batch(
        self,
        requests: list[tuple[np.ndarray, FaceObservation]],
    ) -> tuple[list[np.ndarray | None], list[str], float]:
        if self.engine is None or not requests:
            return [None] * len(requests), [""] * len(requests), 0.0

        embeddings: list[np.ndarray | None] = [None] * len(requests)
        errors = [""] * len(requests)
        embedding_ms = 0.0
        batch_size = max(1, self.config.recognition_batch_size)

        for start in range(0, len(requests), batch_size):
            chunk = requests[start : start + batch_size]
            frames = [frame for frame, _observation in chunk]
            observations = [observation for _frame, observation in chunk]
            batch_started = time.perf_counter()
            try:
                chunk_embeddings = self.engine.extract_embeddings(frames, observations)
                for offset, embedding in enumerate(chunk_embeddings):
                    embeddings[start + offset] = embedding
            except Exception:
                # A malformed face should not fail the rest of the batch.
                for offset, (frame, observation) in enumerate(chunk):
                    try:
                        embeddings[start + offset] = self.engine.extract_embedding(
                            frame,
                            observation,
                        )
                    except Exception as exc:
                        errors[start + offset] = f"{type(exc).__name__}: {exc}"
            embedding_ms += (time.perf_counter() - batch_started) * 1000

        return embeddings, errors, embedding_ms

    def _recognize_tracks(
        self,
        items: list[tuple[np.ndarray, Track, FaceObservation, float, str]],
    ) -> tuple[int, float]:
        if self.engine is None:
            return 0, 0.0
        recognized = 0
        embeddings, errors, embedding_ms = self._extract_embedding_batch(
            [(frame, observation) for frame, _track, observation, _now, _generation in items]
        )
        for item, embedding, error in zip(items, embeddings, errors, strict=True):
            _frame, track, _observation, _now, generation = item
            if embedding is None:
                if error:
                    self.error = f"人脸特征提取失败：{error}"
                continue
            match = self.store.search(embedding, self.config.weak_threshold)
            match.strong = self._is_strong_match(match)
            with self._tracker_lock:
                current = self.tracker.tracks.get(track.track_id)
                if current is not track or current.state == "LOST" or current.generation != generation:
                    continue
                self._prepare_evidence(current, _now)
                current.add_embedding(embedding)
                current.match_history.append(match)
                image = _registration_face_image_bytes(
                    _frame, _observation.bbox,
                    self.config.registration_crop_margin_ratio,
                )
                if image and _observation.enrollment_eligible:
                    current.paired_samples.append((embedding.copy(), image))
                self._update_identity_state(current, self.tracker.tracks)
                self._maybe_create_temporary_identity(current)
                self._apply_identity_conflicts([
                    item for item in self.tracker.active_tracks()
                    if item.track_id in self.tracker._last_seen_track_ids
                ])
            recognized += 1
        return recognized, embedding_ms

    def resolve_frame(
        self,
        frame: np.ndarray,
        *,
        session_id: str,
        source_ts: int | None = None,
        max_faces: int = 5,
        return_face_image: bool = True,
    ) -> dict:
        self.ensure_engine_loaded()
        assert self.engine is not None

        now = time.time()
        session = self._session_state(session_id, now)
        timings: dict[str, float | int | bool] = {}
        face_items: list[tuple[Track, FaceObservation, str]] = []

        detect_started = time.perf_counter()
        observations, quality_debug = self.engine.detect(frame)
        observations = observations[:max_faces]
        timings["detect_ms"] = (time.perf_counter() - detect_started) * 1000
        timings["detected_faces"] = len(observations)
        timings.update(quality_debug)

        track_started = time.perf_counter()
        with self._session_lock:
            tracked_pairs = session.tracker.update(observations, now)
            session.last_seen_at = now
        tracked_pairs = tracked_pairs[:max_faces]
        fresh_track_ids = {
            track.track_id for track, _observation in tracked_pairs
        }
        timings["track_ms"] = (time.perf_counter() - track_started) * 1000
        timings["tracked_faces"] = len(tracked_pairs)

        embedding_ms = 0.0
        recognized_tracks = 0
        skipped_recognition_tracks = 0
        identity_started = time.perf_counter()
        recognition_requests: list[tuple[np.ndarray, FaceObservation]] = []
        recognition_indexes: list[int] = []
        for track, observation in tracked_pairs:
            face_error = ""
            try:
                with self._session_lock:
                    current = session.tracker.tracks.get(track.track_id)
                    if current is None:
                        current = track
                    self._expire_identity(current, now)
                    should_recognize = (
                        observation.recognition_eligible
                        and now - current.last_recognized_at >= self.config.recognize_interval
                    )
                if should_recognize:
                    recognition_indexes.append(len(face_items))
                    recognition_requests.append((frame, observation))
                else:
                    skipped_recognition_tracks += 1
                    track = current
            except Exception as exc:
                face_error = f"{type(exc).__name__}: {exc}"

            face_items.append((track, observation, face_error))

        embeddings, embedding_errors, embedding_ms = self._extract_embedding_batch(
            recognition_requests
        )
        for index, embedding, embedding_error in zip(
            recognition_indexes,
            embeddings,
            embedding_errors,
            strict=True,
        ):
            track, observation, face_error = face_items[index]
            if embedding is None:
                face_items[index] = (
                    track,
                    observation,
                    embedding_error or "人脸特征提取失败",
                )
                continue
            try:
                match = self.store.search(embedding, self.config.weak_threshold)
                match.strong = self._is_strong_match(match)
                image = _registration_face_image_bytes(
                    frame, observation.bbox,
                    self.config.registration_crop_margin_ratio,
                )
                with self._session_lock:
                    current = session.tracker.tracks.get(track.track_id)
                    if current is None:
                        current = track
                    current.last_recognized_at = now
                    self._prepare_evidence(current, now)
                    current.add_embedding(embedding)
                    current.match_history.append(match)
                    if image and observation.enrollment_eligible:
                        current.paired_samples.append((embedding.copy(), image))
                        current.update_best_face(image, observation.quality_score)
                    self._update_identity_state(current, session.tracker.tracks)
                    self._maybe_auto_register_unknown(current)
                face_items[index] = (current, observation, face_error)
                recognized_tracks += 1
            except Exception as exc:
                face_items[index] = (
                    track,
                    observation,
                    f"{type(exc).__name__}: {exc}",
                )

        with self._session_lock:
            expiry_now = time.time()
            for track, _observation, _error in face_items:
                self._expire_identity(track, expiry_now)
            self._apply_identity_conflicts([track for track, _observation, _error in face_items])

            faces = [
                self._resolved_face_payload(
                    frame,
                    track,
                    observation,
                    return_face_image=return_face_image,
                    error=face_error,
                    face_status="fresh",
                    annotation_age_ms=0,
                )
                for track, observation, face_error in face_items
            ]
        carryover_tracks = []
        if len(faces) < max_faces:
            with self._session_lock:
                carryover_tracks = self._carryover_tracks(
                    session,
                    fresh_track_ids=fresh_track_ids,
                    now=now,
                    limit=max_faces - len(faces),
                )
            for track in carryover_tracks:
                age_ms = max(
                    0,
                    round((now - track.last_seen_at) * 1000),
                )
                quality = (
                    float(track.quality_history[-1])
                    if track.quality_history
                    else 0.0
                )
                faces.append(
                    self._resolved_face_payload(
                        frame,
                        track,
                        FaceObservation(
                            bbox=track.bbox,
                            embedding=None,
                            detection_score=0.0,
                            quality_score=quality,
                            enrollment_eligible=False,
                            enrollment_reject_reason="no_fresh_registration_sample",
                        ),
                        return_face_image=return_face_image,
                        face_status="tracked",
                        annotation_age_ms=age_ms,
                    )
                )
        face_status = (
            "fresh"
            if face_items
            else "tracked"
            if carryover_tracks
            else "empty"
        )
        annotation_age_ms = max(
            (
                int(face.get("annotation_age_ms") or 0)
                for face in faces
            ),
            default=0,
        )

        timings["embedding_ms"] = embedding_ms
        timings["identity_ms"] = (time.perf_counter() - identity_started) * 1000
        timings["recognized_tracks"] = recognized_tracks
        timings["skipped_recognition_tracks"] = skipped_recognition_tracks
        timings["carryover_faces"] = len(carryover_tracks)
        rounded_timings = {
            key: round(value, 2) if isinstance(value, float) else value
            for key, value in timings.items()
        }
        self._record_timings(timings)
        return {
            "ok": True,
            "session_id": session_id,
            "source_ts": source_ts,
            "faces": faces,
            "face_status": face_status,
            "annotation_age_ms": annotation_age_ms,
            "timings": rounded_timings,
        }

    def _carryover_tracks(
        self,
        session: FaceSessionState,
        *,
        fresh_track_ids: set[int],
        now: float,
        limit: int,
    ) -> list[Track]:
        return sorted(
            (
                track
                for track in session.tracker.active_tracks()
                if track.track_id not in fresh_track_ids
                and now - track.last_seen_at
                <= self.config.track_result_hold_sec
            ),
            key=lambda track: track.last_seen_at,
            reverse=True,
        )[: max(0, limit)]

    def active_session_tracks(self, session_id: str) -> list[dict]:
        with self._session_lock:
            session = self._sessions.get(session_id)
            if session is None:
                return []
            return [track.to_public_dict() for track in session.tracker.active_tracks()]

    def register_identity(
        self,
        *,
        session_id: str,
        track_id: int | None,
        display_name: str,
        person_id: str | None = None,
    ) -> dict:
        if track_id is None:
            raise ValueError("当前版本需要提供 track_id 注册身份")
        with self._session_lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise ValueError(f"session_id={session_id} 不存在或没有活跃 track")
            track = session.tracker.tracks.get(track_id)
            if not track:
                raise ValueError(f"track_id={track_id} 不存在或已丢失")
            embeddings = [s[0] for s in track.paired_samples]
            if not embeddings:
                raise ValueError("当前 track 还没有合格的正脸注册样本")
            images = [s[1] for s in track.paired_samples]
            generation = track.generation
        embeddings, images = self._approved_samples(embeddings, images, manual=True)
        with self._session_lock:
            current_session = self._sessions.get(session_id)
            if (current_session is not session or session.tracker.tracks.get(track_id) is not track
                    or track.generation != generation or track.state == "LOST"):
                raise ValueError("轨迹已变化，请使用当前轨迹重新注册")
            created_person_id = self.store.add_identity(
                display_name,
                embeddings,
                person_id=person_id,
                is_temporary=False,
                sample_images=images,
            )
            track.confirmed_identity = created_person_id
            track.confirmed_name = display_name
            track.candidate_identity = None
            track.candidate_name = None
            track.state = "CONFIRMED"
            track.confirmed_at = track.last_identity_support_at = time.time()
            track.identity_confidence = 1.0
            track.identity_reason = "manual_registered"
        identity = self.store.get_identity(created_person_id) or {}
        return {
            "person_id": created_person_id,
            "display_name": display_name,
            "sample_count": int(identity.get("sample_count") or len(embeddings)),
        }

    def register_identity_images(
        self,
        frames: list[np.ndarray],
        *,
        display_name: str,
        person_id: str | None = None,
    ) -> dict:
        self.ensure_engine_loaded()
        assert self.engine is not None
        embeddings: list[np.ndarray] = []
        sample_images: list[bytes | None] = []
        for frame in frames:
            observations, _quality_debug = self.engine.detect(frame)
            if not observations:
                continue
            if len(observations) != 1:
                continue
            observation = observations[0]
            if not observation.enrollment_eligible:
                continue
            embedding = self.engine.extract_embedding(frame, observation)
            embeddings.append(embedding)
            sample_images.append(_registration_face_image_bytes(
                frame, observation.bbox,
                self.config.registration_crop_margin_ratio,
            ))
        if not embeddings:
            raise ValueError("没有可用于注册的有效人脸图片")
        embeddings, sample_images = self._approved_samples(embeddings, sample_images, manual=True)
        created_person_id = self.store.add_identity(
            display_name,
            embeddings,
            person_id=person_id,
            is_temporary=False,
            sample_images=sample_images,
        )
        identity = self.store.get_identity(created_person_id) or {}
        return {
            "person_id": created_person_id,
            "display_name": display_name,
            "sample_count": int(identity.get("sample_count") or len(embeddings)),
        }

    def _session_state(self, session_id: str, now: float) -> FaceSessionState:
        cleaned = str(session_id or "").strip() or "default"
        with self._session_lock:
            state = self._sessions.get(cleaned)
            if state is None:
                state = FaceSessionState(
                    tracker=FaceTracker(self.config),
                    last_seen_at=now,
                )
                self._sessions[cleaned] = state
            return state

    def drop_session(self, session_id: str) -> None:
        cleaned = str(session_id or "").strip() or "default"
        with self._session_lock:
            self._sessions.pop(cleaned, None)

    def _resolved_face_payload(
        self,
        frame: np.ndarray,
        track: Track,
        observation: FaceObservation,
        *,
        return_face_image: bool,
        error: str = "",
        face_status: str = "fresh",
        annotation_age_ms: int = 0,
    ) -> dict:
        if error:
            status = "error"
            reason = "embedding_failed"
        elif track.identity_conflict_with_track_id is not None:
            status = "conflict"
            reason = track.identity_reason or "duplicate_active_identity"
        elif track.confirmed_identity and _is_public_person_id(track.confirmed_identity):
            status = "confirmed"
            reason = track.identity_reason or "vote_confirmed"
        elif track.candidate_identity and _is_public_person_id(track.candidate_identity):
            status = "candidate"
            reason = track.identity_reason or "vote_candidate"
        else:
            status = "unknown"
            reason = track.identity_reason or "no_match"

        person_id = ""
        display_name = ""
        if status in {"confirmed", "conflict"}:
            person_id = track.confirmed_identity or ""
            display_name = track.confirmed_name or ""
        elif status == "candidate":
            person_id = track.candidate_identity or ""
            display_name = track.candidate_name or ""

        return {
            "track_id": track.track_id,
            "track_generation": track.generation,
            "person_id": person_id,
            "display_name": display_name,
            **self.store.identity_fields(person_id),
            **({'display_name': '待确认'} if status not in {'candidate', 'confirmed'} else {}),
            "identity_status": status,
            "identity_reason": error or reason,
            "identity_conflict_with_track_id": track.identity_conflict_with_track_id,
            "identity_vote_counts": dict(track.identity_vote_counts),
            "identity_vote_hits": int(track.identity_vote_hits),
            "identity_misses": track.identity_misses,
            "identity_evidence_age_ms": (
                max(0, round((time.time() - track.last_identity_support_at) * 1000))
                if track.last_identity_support_at else None
            ),
            "candidate_hits": int(self.config.candidate_hits),
            "confirm_hits": int(self.config.confirm_hits),
            "confidence": round(float(track.identity_confidence), 4),
            "bbox": list(track.bbox),
            "quality_score": round(float(observation.quality_score), 2),
            "detection_score": round(float(observation.detection_score), 4),
            "face_image": _face_image_data_url(frame, track.bbox) if return_face_image else "",
            "best_face_image": _image_bytes_data_url(track.best_face_image) if return_face_image else "",
            "best_face_quality_score": round(float(track.best_face_quality_score), 2),
            "track_age": round(float(track.age), 2),
            "recognition_sample_count": len(track.embedding_buffer),
            "registration_sample_count": len(track.paired_samples),
            "enrollment_eligible": bool(observation.enrollment_eligible),
            "enrollment_reject_reason": observation.enrollment_reject_reason,
            "face_status": face_status,
            "annotation_age_ms": max(0, int(annotation_age_ms)),
        }

    def _is_strong_match(self, match) -> bool:
        return bool(
            match.person_id
            and match.score >= self.config.strong_threshold
            and match.score - match.runner_up_score >= self.config.identity_match_margin
        )

    def _reset_track_identity(self, track: Track, reason: str) -> None:
        # A new generation fences old face samples.
        track.generation = uuid4().hex
        track.confirmed_identity = track.confirmed_name = None
        track.candidate_identity = track.candidate_name = None
        track.temporary_person_id = None
        track.confirmed_at = track.last_identity_support_at = 0.0
        track.last_evidence_at = 0.0
        track.identity_confidence = 0.0
        track.identity_misses = 0
        track.identity_conflict_with_track_id = None
        track.conflict_until = 0.0
        track.match_history.clear()
        track.embedding_buffer.clear()
        track.paired_samples.clear()
        track.best_face_image = None
        track.best_face_quality_score = 0.0
        track.refresh_vote_counts()
        track.state = "UNKNOWN"
        track.identity_reason = reason

    def _expire_identity(self, track: Track, now: float) -> None:
        supported_at = track.last_identity_support_at or track.confirmed_at
        if track.confirmed_identity and supported_at and now - supported_at > self.config.identity_hold_sec:
            self._reset_track_identity(track, "identity_evidence_expired")
        elif not track.confirmed_identity and track.last_evidence_at and now - track.last_evidence_at > self.config.identity_hold_sec:
            self._reset_track_identity(track, "candidate_evidence_expired")

    def _prepare_evidence(self, track: Track, now: float) -> None:
        self._expire_identity(track, now)
        track.last_evidence_at = now

    def _update_identity_state(
        self,
        track: Track,
        tracks: dict[int, Track] | None = None,
    ) -> None:
        now = time.time()
        latest = track.match_history[-1] if track.match_history else None
        if track.confirmed_identity:
            supports_current = bool(
                latest and latest.strong and latest.person_id
                and latest.person_id == track.confirmed_identity
            )
            if supports_current:
                track.last_identity_support_at = now
                track.identity_misses = 0
                track.identity_confidence = latest.score
                track.refresh_vote_counts()
            else:
                track.identity_misses += 1
                if track.identity_misses >= self.config.identity_reject_hits:
                    self._reset_track_identity(track, "identity_evidence_rejected")
            # Never switch an established binding using votes collected before
            # the contradiction. Reconfirmation starts with clean evidence.
            return
        strong_matches = [
            item for item in track.match_history if item.person_id and item.strong
        ]
        if not strong_matches:
            track.candidate_identity = None
            track.candidate_name = None
            track.refresh_vote_counts()
            if not track.confirmed_identity:
                track.state = "UNKNOWN"
                track.identity_confidence = 0.0
                track.identity_reason = "no_match"
            return

        counter = Counter(item.person_id for item in strong_matches)
        identity_key, hits = counter.most_common(1)[0]
        best = next(item for item in reversed(strong_matches) if item.person_id == identity_key)
        person_id = best.person_id
        track.identity_confidence = best.score
        track.identity_vote_counts = dict(counter)
        track.identity_vote_hits = int(hits)

        latest_supports = bool(latest and latest.strong and latest.person_id and latest.person_id == identity_key)
        if hits >= self.config.confirm_hits and hits > len(track.match_history) / 2 and latest_supports:
            track.confirmed_identity = person_id
            track.confirmed_name = best.display_name
            track.candidate_identity = None
            track.candidate_name = None
            track.state = "CONFIRMED"
            track.identity_reason = "vote_confirmed"
            track.confirmed_at = track.confirmed_at or time.time()
            track.last_identity_support_at = now
            self.store.mark_seen(person_id)
        elif hits >= self.config.candidate_hits and latest_supports:
            track.candidate_identity = person_id
            track.candidate_name = best.display_name
            track.state = "CANDIDATE"
            track.identity_reason = "vote_candidate"
        else:
            track.candidate_identity = track.candidate_name = None
            track.state = "UNKNOWN"
            track.identity_reason = "ambiguous_votes"

    def _apply_identity_conflicts(self, tracks: list[Track]) -> None:
        now = time.time()
        active = [track for track in tracks if track.state != "LOST"]
        for track in active:
            if track.identity_conflict_with_track_id is not None and now < track.conflict_until:
                continue
            track.identity_conflict_with_track_id = None
            if track.state == "CONFLICT":
                if track.confirmed_identity:
                    track.state = "CONFIRMED"
                    track.identity_reason = "vote_confirmed"
                elif track.candidate_identity:
                    track.state = "CANDIDATE"
                    track.identity_reason = "vote_candidate"
                else:
                    track.state = "UNKNOWN"
                    track.identity_reason = "no_match"

        by_person_id: dict[str, list[Track]] = {}
        for track in active:
            person_id = track.confirmed_identity or track.candidate_identity
            if not _is_public_person_id(person_id):
                continue
            by_person_id.setdefault(person_id, []).append(track)

        for _person_id, candidates in by_person_id.items():
            if len(candidates) <= 1:
                continue
            winner = self._conflict_winner(candidates)
            for track in candidates:
                if track.track_id == winner.track_id:
                    continue
                track.identity_conflict_with_track_id = winner.track_id
                track.conflict_until = now + self.config.identity_conflict_hold_sec
                track.state = "CONFLICT"
                track.identity_reason = "duplicate_active_identity"

    def _conflict_winner(self, tracks: list[Track]) -> Track:
        # Keep the established owner; per-frame quality must not swap owners.
        return min(tracks, key=lambda track: (
            not bool(track.confirmed_identity),
            track.identity_conflict_with_track_id is not None,
            track.confirmed_at or track.created_at,
            track.track_id,
        ))

    def _maybe_auto_register_unknown(self, track: Track) -> None:
        if not self.config.auto_register_unknown:
            return
        if track.confirmed_identity or track.candidate_identity:
            return
        if track.age < self.config.unknown_create_min_duration:
            return
        if len(track.paired_samples) < self.config.unknown_create_min_samples:
            return
        registration_embeddings = [sample[0] for sample in track.paired_samples]
        averaged = normalize_embedding(np.mean(np.stack(registration_embeddings), axis=0))
        if averaged is None:
            return
        duplicate = self.store.search(averaged, self.config.weak_threshold)
        if duplicate.person_id or any(item.person_id for item in track.match_history):
            # Existing/ambiguous candidates must pass normal temporal voting;
            # averaging is not a shortcut to confirmation or duplicate enrolment.
            return
        samples = np.stack(registration_embeddings)
        if float(np.min(samples @ samples.T)) < self.config.strong_threshold:
            track.identity_reason = "inconsistent_registration_samples"
            return
        embeddings = registration_embeddings
        images = [sample[1] for sample in track.paired_samples]
        try:
            embeddings, images = self._approved_samples(
                embeddings, images, minimum=self.config.unknown_create_min_samples,
            )
        except ImageQualityError as exc:
            track.identity_reason = str(exc)
            return
        display_name = "访客"
        created_person_id = self.store.add_identity(
            display_name,
            embeddings,
            is_temporary=False,
            sample_images=images,
        )
        track.confirmed_identity = created_person_id
        track.confirmed_name = display_name
        track.state = "CONFIRMED"
        track.confirmed_at = track.last_identity_support_at = time.time()
        track.identity_confidence = 0.0
        track.identity_reason = "auto_registered"

    def _maybe_create_temporary_identity(self, track: Track) -> None:
        if track.best_identity or track.temporary_person_id:
            return
        if track.age < self.config.unknown_create_min_duration:
            return
        if len(track.paired_samples) < self.config.unknown_create_min_samples:
            return
        embeddings = [sample[0] for sample in track.paired_samples]
        images = [sample[1] for sample in track.paired_samples]
        averaged = normalize_embedding(np.mean(np.stack(embeddings), axis=0))
        if averaged is None:
            return
        duplicate = self.store.search(averaged, self.config.weak_threshold)
        if duplicate.person_id:
            track.temporary_person_id = duplicate.person_id
            track.identity_confidence = duplicate.score
            return
        if self.store.quality_gate is not None:
            try:
                embeddings, images = self._approved_samples(
                    [sample[0] for sample in track.paired_samples],
                    [sample[1] for sample in track.paired_samples],
                    minimum=self.config.unknown_create_min_samples,
                )
            except ImageQualityError as exc:
                track.identity_reason = str(exc)
                return
        person_id = self.store.add_identity(
            f"Unknown {int(time.time())}",
            embeddings,
            is_temporary=True,
            sample_images=images,
        )
        track.temporary_person_id = person_id
        track.identity_confidence = 0.0

    def _draw_overlay(self, frame: np.ndarray, now: float) -> np.ndarray:
        with self._tracker_lock:
            active_tracks = list(self.tracker.active_tracks())
        for track in active_tracks:
            x1, y1, x2, y2 = track.bbox
            color = (52, 211, 153) if track.state == "CONFIRMED" else (56, 189, 248)
            if track.state == "UNKNOWN":
                color = (250, 204, 21)
            label = (
                f"track {track.track_id} | face {track.best_identity or 'unknown'} "
                f"| {track.best_name} | {track.state} {track.identity_confidence:.2f}"
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - 28)), (x2, y1), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 6, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )

        status = "RUNNING" if self.running else "STOPPED"
        cv2.putText(
            frame,
            f"{status} | {time.strftime('%H:%M:%S', time.localtime(now))}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def _copy_latest_frame(self) -> np.ndarray | None:
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def status(self) -> dict:
        with self._tracker_lock:
            tracks = [track.to_public_dict() for track in self.tracker.active_tracks()]
        with self._lock:
            timings = dict(self._timing_latest)
            return {
                "running": self.running,
                "error": self.error,
                "tracks": tracks,
                "identities": self.store.list_identities(),
                "timings": timings,
            }

    def register_track(self, track_id: int, display_name: str) -> dict:
        with self._tracker_lock:
            track = self.tracker.tracks.get(track_id)
            if not track:
                raise ValueError(f"track_id={track_id} 不存在或已丢失")
            embeddings = [sample[0] for sample in track.paired_samples] or list(track.embedding_buffer)
            if not embeddings:
                raise ValueError("当前 track 还没有可用于注册的高质量人脸样本")
            images = [sample[1] for sample in track.paired_samples]
            generation = track.generation
        embeddings, images = self._approved_samples(embeddings, images, manual=True)
        with self._tracker_lock:
            if (self.tracker.tracks.get(track_id) is not track
                    or track.generation != generation or track.state == "LOST"):
                raise ValueError("轨迹已变化，请使用当前轨迹重新注册")
            person_id = self.store.add_identity(
                display_name,
                embeddings,
                is_temporary=False,
                sample_images=images,
            )
            track.confirmed_identity = person_id
            track.confirmed_name = display_name
            track.state = "CONFIRMED"
            track.identity_confidence = 1.0
            track.identity_reason = "manual_registered"
            track.confirmed_at = track.last_identity_support_at = time.time()
        return {"person_id": person_id, "display_name": display_name}

    def _record_timings(
        self,
        timings: dict[str, float | int | bool],
        *,
        force_log: bool = False,
    ) -> None:
        if not timings:
            return
        rounded = {
            key: round(value, 2) if isinstance(value, float) else value
            for key, value in timings.items()
        }
        with self._lock:
            self._timing_latest.update(rounded)
            for key, value in timings.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                self._timing_totals[key] = self._timing_totals.get(key, 0.0) + float(value)
                self._timing_counts[key] = self._timing_counts.get(key, 0) + 1

            now = time.monotonic()
            should_log = force_log or (
                self.config.enable_timing_logs
                and now - self._timing_last_log_at >= self.config.timing_log_interval
            )
            if not should_log:
                return

            averages = {
                key: self._timing_totals[key] / max(1, self._timing_counts[key])
                for key in self._timing_totals
            }
            self._timing_totals.clear()
            self._timing_counts.clear()
            self._timing_last_log_at = now

        ordered_keys = [
            "camera_loop_ms",
            "detection_loop_ms",
            "render_loop_ms",
            "insightface_detect_ms",
            "bytetrack_update_ms",
            "queued_recognition_tracks",
            "face_embedding_ms",
            "face_identity_ms",
            "draw_overlay_ms",
            "jpeg_encode_ms",
            "model_load_ms",
        ]
        parts = [
            f"{key}={averages[key]:.1f}"
            for key in ordered_keys
            if key in averages
        ]
        with self._lock:
            latest = dict(self._timing_latest)
        quality_keys = [
            "raw_faces",
            "accepted_faces",
            "reject_low_score",
            "reject_small_face",
            "reject_blur",
        ]
        quality_parts = [
            f"{key}={latest[key]}"
            for key in quality_keys
            if key in latest
        ]
        parts.extend(quality_parts)
        print("[perf] " + " ".join(parts), flush=True)


service = RealtimeFaceService()


def _is_public_person_id(person_id: str | None) -> bool:
    if not person_id:
        return False
    if not person_id.startswith("person_"):
        return False
    suffix = person_id.removeprefix("person_")
    return suffix.isdigit() and len(suffix) >= 4


def _face_image_data_url(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> str:
    image = _face_image_bytes(frame, bbox)
    return _image_bytes_data_url(image)


def _face_image_bytes(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> bytes | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width, int(x1)))
    x2 = max(0, min(width, int(x2)))
    y1 = max(0, min(height, int(y1)))
    y2 = max(0, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    ok, buffer = cv2.imencode(".jpg", crop)
    if not ok:
        return None
    return buffer.tobytes()


def _registration_face_image_bytes(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    margin_ratio: float,
) -> bytes | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(value) for value in bbox]
    face_width = max(0, x2 - x1)
    face_height = max(0, y2 - y1)
    ratio = max(0.0, float(margin_ratio))
    margin_x = int(round(face_width * ratio))
    margin_y = int(round(face_height * ratio))
    expanded = (
        max(0, x1 - margin_x),
        max(0, y1 - margin_y),
        min(width, x2 + margin_x),
        min(height, y2 + margin_y),
    )
    return _face_image_bytes(frame, expanded)


def _image_bytes_data_url(image: bytes | None) -> str:
    if not image:
        return ""
    encoded = base64.b64encode(image).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _repeat_image(image: bytes | None, count: int) -> list[bytes | None]:
    return [image for _ in range(max(0, count))]
