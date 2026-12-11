# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Local quality-only SDK adapter, isolated from recognition and its gallery."""
from __future__ import annotations

import math
import multiprocessing
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .image_quality import QualityDecision


def assess(session, sdk, image: bytes, threshold: float) -> QualityDecision:
    if not image or len(image) > 5 * 1024 * 1024:
        return QualityDecision(False, "quality_invalid_image")
    frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return QualityDecision(False, "quality_invalid_image")
    faces = session.face_detection(frame)
    if len(faces) != 1:
        return QualityDecision(False, "quality_face_count")
    results = session.face_pipeline(frame, faces, sdk.HF_ENABLE_QUALITY)
    if len(results) != 1:
        return QualityDecision(False, "invalid_quality_response", True)
    score = float(results[0].quality_confidence)
    if not math.isfinite(score) or not 0 <= score <= 1:
        return QualityDecision(False, "invalid_quality_response", True)
    return QualityDecision(score >= threshold,
                           "quality_passed" if score >= threshold else "quality_low_score")


def _worker(connection, model_path, threshold):
    session = None
    try:
        import inspireface as sdk
        # Explicit local resource pack: never auto-download a model.
        if not sdk.launch(resource_path=model_path):
            raise RuntimeError("model initialization failed")
        session = sdk.InspireFaceSession(
            sdk.HF_ENABLE_QUALITY, sdk.HF_DETECT_MODE_ALWAYS_DETECT,
            max_detect_num=10,
        )
        connection.send("ready")
        while True:
            image = connection.recv()
            if image is None:
                break
            try:
                decision = assess(session, sdk, image, threshold)
            except Exception:
                decision = QualityDecision(False, "quality_inference_failed", True)
            connection.send(decision)
    except Exception:
        try:
            connection.send(QualityDecision(False, "quality_backend_unavailable", True))
        except (OSError, EOFError):
            pass
    finally:
        if session is not None:
            session.release()
        connection.close()


class InspireQualityClient:
    """One serialized SDK process; timeout kills it, never approves late results."""

    def __init__(self, model_path, *, threshold=0.6, timeout=10.0):
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("InspireFace quality threshold must be in (0, 1]")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Image quality timeout must be positive")
        self.model_path = str(model_path) if model_path else ""
        self.threshold, self.timeout = threshold, timeout
        self._lock = threading.Lock()
        self._process = self._connection = None
        self._closed = False
        self._retry_at = 0.0
        self.reason = "quality_not_initialized"

    def _stop(self):
        if self._process is not None:
            if self._process.pid is not None:
                if self._process.is_alive():
                    self._process.terminate()
                self._process.join(timeout=1)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=1)
            self._process.close()
        if self._connection is not None:
            self._connection.close()
        self._process = self._connection = None

    def _receive(self, deadline):
        if not self._connection.poll(max(0, deadline - time.monotonic())):
            raise TimeoutError
        return self._connection.recv()

    def check_image(self, image):
        with self._lock:
            if self._closed:
                return QualityDecision(False, "quality_backend_closed", True)
            if not self.model_path or not Path(self.model_path).is_file():
                self.reason = "quality_model_unconfigured"
                return QualityDecision(False, self.reason, True)
            if time.monotonic() < self._retry_at:
                return QualityDecision(False, self.reason, True)
            deadline = time.monotonic() + self.timeout
            try:
                if self._process is None:
                    ctx = multiprocessing.get_context("spawn")
                    self._connection, child = ctx.Pipe()
                    self._process = ctx.Process(target=_worker,
                        args=(child, self.model_path, self.threshold), daemon=True)
                    try:
                        self._process.start()
                    finally:
                        child.close()
                    if self._receive(deadline) != "ready":
                        raise RuntimeError("quality initialization failed")
                self._connection.send(bytes(image))
                result = self._receive(deadline)
                if not isinstance(result, QualityDecision):
                    raise RuntimeError("invalid quality response")
                self.reason = result.reason
                return result
            except Exception as exc:
                self.reason = ("quality_timeout" if isinstance(exc, TimeoutError)
                               else "quality_backend_unavailable")
                self._stop()
                self._retry_at = time.monotonic() + 30
                return QualityDecision(False, self.reason, True)

    def close(self):
        with self._lock:
            self._closed = True
            self._stop()
