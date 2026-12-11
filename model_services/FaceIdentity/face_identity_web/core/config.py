# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.toml"
CONFIG_PATH = Path(os.environ.get("FACE_CONFIG") or DEFAULT_CONFIG_PATH)
PROJECT_ROOT = Path(__file__).resolve().parents[4]


def load_file_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("rb") as file:
        data = tomllib.load(file)
    return data.get("face_identity", data)


FILE_CONFIG = load_file_config()


def config_value(name: str, default: object) -> object:
    if name in os.environ:
        return os.environ[name]
    key = name.lower()
    return FILE_CONFIG.get(key, default)


def config_bool(name: str, default: bool) -> bool:
    value = config_value(name, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def config_int(name: str, default: int) -> int:
    return int(config_value(name, default))


def config_float(name: str, default: float) -> float:
    return float(config_value(name, default))


def config_str(name: str, default: str) -> str:
    return str(config_value(name, default))


def config_path(name: str, default: str) -> Path:
    return Path(config_str(name, default))


def config_project_path(name: str, default: str) -> Path:
    path = config_path(name, default)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class FaceConfig:
    image_quality_enabled: bool = config_bool('IMAGE_QUALITY_ENABLED', False)
    image_quality_backend: str = config_str('IMAGE_QUALITY_BACKEND', 'inspireface')
    inspireface_model_path: str = config_str('INSPIREFACE_MODEL_PATH', '')
    inspireface_quality_threshold: float = config_float('INSPIREFACE_QUALITY_THRESHOLD', 0.6)
    image_quality_workers: int = config_int('IMAGE_QUALITY_WORKERS', 2)
    image_quality_capacity: int = config_int('IMAGE_QUALITY_CAPACITY', 32)
    image_quality_timeout_sec: float = config_float('IMAGE_QUALITY_TIMEOUT_SEC', 10.0)
    image_quality_manual_wait_sec: float = config_float('IMAGE_QUALITY_MANUAL_WAIT_SEC', 15.0)
    data_dir: Path = config_path("FACE_DB_DIR", "face_db")
    model_name: str = config_str("INSIGHTFACE_MODEL", "buffalo_l")
    model_root: Path = config_project_path("INSIGHTFACE_ROOT", "model_services/FaceIdentity")
    insightface_provider: str = config_str(
        "INSIGHTFACE_PROVIDER", "CPUExecutionProvider"
    )
    insightface_ctx_id: int = config_int("INSIGHTFACE_CTX_ID", -1)
    camera_index: int = config_int("CAMERA_INDEX", 0)
    frame_width: int = config_int("FRAME_WIDTH", 640)
    frame_height: int = config_int("FRAME_HEIGHT", 480)
    camera_fps: float = config_float("CAMERA_FPS", 30)
    render_fps: float = config_float("RENDER_FPS", 15)
    jpeg_quality: int = config_int("JPEG_QUALITY", 70)
    det_size: int = config_int("DET_SIZE", 320)

    detect_fps: float = config_float("DETECT_FPS", 2)
    recognize_interval: float = config_float("RECOGNIZE_INTERVAL", 0.5)
    recognition_batch_size: int = config_int("RECOGNITION_BATCH_SIZE", 4)
    min_face_width: int = config_int("MIN_FACE_WIDTH", 50)
    min_detection_score: float = config_float("MIN_DETECTION_SCORE", 0.6)
    blur_threshold: float = config_float("BLUR_THRESHOLD", 25)
    registration_min_face_width: int = config_int("REGISTRATION_MIN_FACE_WIDTH", 100)
    registration_blur_threshold: float = config_float("REGISTRATION_BLUR_THRESHOLD", 30)
    registration_crop_margin_ratio: float = config_float(
        "REGISTRATION_CROP_MARGIN_RATIO", 0.12
    )
    registration_max_roll_deg: float = config_float("REGISTRATION_MAX_ROLL_DEG", 15)
    registration_min_landmark_symmetry: float = config_float(
        "REGISTRATION_MIN_LANDMARK_SYMMETRY", 0.45
    )
    registration_min_eye_width_ratio: float = config_float(
        "REGISTRATION_MIN_EYE_WIDTH_RATIO", 0.22
    )

    iou_match_threshold: float = config_float("IOU_MATCH_THRESHOLD", 0.25)
    embedding_match_threshold: float = config_float("EMBEDDING_MATCH_THRESHOLD", 0.35)
    track_lost_timeout: float = config_float("TRACK_LOST_TIMEOUT", 3.0)
    track_result_hold_sec: float = config_float("TRACK_RESULT_HOLD_SEC", 0.3)
    reid_recent_lost_timeout: float = config_float("REID_RECENT_LOST_TIMEOUT", 6.0)
    tracker_match_threshold: float = config_float("TRACKER_MATCH_THRESHOLD", 0.55)
    tracker_embedding_weight: float = config_float("TRACKER_EMBEDDING_WEIGHT", 0.15)
    bytetrack_track_thresh: float = config_float("BYTETRACK_TRACK_THRESH", 0.25)
    bytetrack_match_thresh: float = config_float("BYTETRACK_MATCH_THRESH", 0.8)
    bytetrack_track_buffer: int = config_int("BYTETRACK_TRACK_BUFFER", 30)
    bytetrack_frame_rate: float = config_float("BYTETRACK_FRAME_RATE", 30)
    bytetrack_min_consecutive_frames: int = int(
        config_value("BYTETRACK_MIN_CONSECUTIVE_FRAMES", 1)
    )

    strong_threshold: float = config_float("STRONG_THRESHOLD", 0.50)
    weak_threshold: float = config_float("WEAK_THRESHOLD", 0.40)
    candidate_hits: int = config_int("CANDIDATE_HITS", 1)
    confirm_hits: int = config_int("CONFIRM_HITS", 3)
    match_history_size: int = config_int("MATCH_HISTORY_SIZE", 6)
    identity_match_margin: float = config_float("IDENTITY_MATCH_MARGIN", 0.05)
    identity_hold_sec: float = config_float("IDENTITY_HOLD_SEC", 3.0)
    identity_reject_hits: int = config_int("IDENTITY_REJECT_HITS", 3)
    identity_conflict_hold_sec: float = config_float("IDENTITY_CONFLICT_HOLD_SEC", 1.0)

    unknown_create_min_duration: float = config_float("UNKNOWN_CREATE_MIN_DURATION", 2.0)
    unknown_create_min_samples: int = config_int("UNKNOWN_CREATE_MIN_SAMPLES", 5)
    auto_register_unknown: bool = config_bool("AUTO_REGISTER_UNKNOWN", False)
    max_samples_per_identity: int = config_int("MAX_SAMPLES_PER_IDENTITY", 20)

    enable_timing_logs: bool = config_bool("ENABLE_TIMING_LOGS", True)
    timing_log_interval: float = config_float("TIMING_LOG_INTERVAL", 2.0)

    stream_max_connections: int = config_int("STREAM_MAX_CONNECTIONS", 32)
    stream_max_inference_workers: int = config_int(
        "STREAM_MAX_INFERENCE_WORKERS", 2
    )
    stream_max_image_bytes: int = config_int(
        "STREAM_MAX_IMAGE_BYTES", 2 * 1024 * 1024
    )
    stream_max_frame_age_ms: int = config_int("STREAM_MAX_FRAME_AGE_MS", 500)
    stream_inference_timeout_sec: float = config_float(
        "STREAM_INFERENCE_TIMEOUT_SEC", 2.5
    )
    stream_session_idle_ttl_sec: float = config_float(
        "STREAM_SESSION_IDLE_TTL_SEC", 30.0
    )
