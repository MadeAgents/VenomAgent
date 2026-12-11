# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core.api_models import (
    HealthResponse,
    IdentityResponse,
    RegisterIdentityRequest,
    RegisterIdentityResponse,
    ResolveFrameRequest,
    ResolveFrameResponse,
    UpdateIdentityRequest,
)
from .core.service import service
from .core.streaming import (
    FaceStreamManager,
    StreamProtocolError,
    decode_frame_packet,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
logger = logging.getLogger("uvicorn.error")
stream_manager = FaceStreamManager(
    service,
    max_workers=service.config.stream_max_inference_workers,
    max_connections=service.config.stream_max_connections,
    max_image_bytes=service.config.stream_max_image_bytes,
    max_frame_age_ms=service.config.stream_max_frame_age_ms,
    inference_timeout_sec=service.config.stream_inference_timeout_sec,
    session_idle_ttl_sec=service.config.stream_session_idle_ttl_sec,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        service.ensure_engine_loaded()
        service.start_quality_checks()
        await stream_manager.start()
        yield
    finally:
        await stream_manager.close()
        await asyncio.to_thread(service.close_quality_checks)


app = FastAPI(title="Local Realtime Face Identity", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get('/api/v1/image-quality/status')
def image_quality_status():
    return service.quality_status()


class StartRequest(BaseModel):
    camera_index: int = 0


class RegisterRequest(BaseModel):
    track_id: int = Field(..., ge=1)
    display_name: str = Field(..., min_length=1, max_length=80)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/identity-admin")
def identity_admin() -> FileResponse:
    return FileResponse(STATIC_DIR / "identity-admin.html")


@app.post("/api/start")
def start_camera(request: StartRequest) -> dict:
    try:
        service.start(request.camera_index)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "running": True}


@app.post("/api/stop")
def stop_camera() -> dict:
    service.stop()
    return {"ok": True, "running": False}


@app.get("/api/status")
def status() -> dict:
    return service.status()


@app.get("/api/identities")
def identities() -> dict:
    return {"identities": service.store.list_identities()}


@app.post("/api/register")
def register(request: RegisterRequest) -> dict:
    try:
        identity = service.register_track(request.track_id, request.display_name.strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "identity": identity}


@app.get("/api/v1/health", response_model=HealthResponse)
def v1_health(warmup: bool = False) -> dict:
    model_load_ms: float | None = None
    error = service.error
    if warmup and service.engine is None:
        started = time.perf_counter()
        try:
            service.ensure_engine_loaded()
            error = None
        except Exception as exc:
            error = str(exc)
        model_load_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "ok": error is None,
        "model_loaded": service.engine is not None,
        "provider": "insightface",
        "model_name": service.config.model_name,
        "store_ready": service.store.sqlite_path.exists(),
        "warmup": warmup,
        "model_load_ms": model_load_ms,
        "error": error,
    }


@app.post("/api/v1/frames/resolve", response_model=ResolveFrameResponse)
def v1_resolve_frame(request: ResolveFrameRequest) -> dict:
    handler_started = time.perf_counter()
    decode_started = time.perf_counter()
    frame = _decode_image_data_url(request.image)
    image_decode_ms = (time.perf_counter() - decode_started) * 1000
    if frame is None:
        raise HTTPException(status_code=400, detail="invalid image")
    try:
        resolve_started = time.perf_counter()
        result = service.resolve_frame(
            frame,
            session_id=request.session_id,
            source_ts=request.source_ts,
            max_faces=request.max_faces,
            return_face_image=request.return_face_image,
        )
        service_resolve_ms = (time.perf_counter() - resolve_started) * 1000
        api_handler_ms = (time.perf_counter() - handler_started) * 1000
        timings = result.setdefault("timings", {})
        timings.update(
            {
                "image_decode_ms": round(image_decode_ms, 2),
                "service_resolve_ms": round(service_resolve_ms, 2),
                "api_handler_ms": round(api_handler_ms, 2),
                "request_image_chars": len(request.image),
            }
        )
        logger.info(
            "face_identity_resolve_timing session_id=%s source_ts=%s "
            "image_chars=%d decode_ms=%.2f detect_ms=%s track_ms=%s "
            "identity_ms=%s service_resolve_ms=%.2f api_handler_ms=%.2f faces=%d",
            request.session_id,
            request.source_ts,
            len(request.image),
            image_decode_ms,
            timings.get("detect_ms"),
            timings.get("track_ms"),
            timings.get("identity_ms"),
            service_resolve_ms,
            api_handler_ms,
            len(result.get("faces") or []),
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.websocket("/api/v2/face-stream")
async def v2_face_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    state = None
    try:
        hello = await asyncio.wait_for(websocket.receive_json(), timeout=5.0)
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            raise StreamProtocolError("INVALID_HELLO", "hello message is required")
        try:
            protocol_version = int(hello.get("protocol_version") or 0)
        except (TypeError, ValueError) as exc:
            raise StreamProtocolError(
                "UNSUPPORTED_PROTOCOL", "protocol_version=2 is required"
            ) from exc
        if protocol_version != 2:
            raise StreamProtocolError(
                "UNSUPPORTED_PROTOCOL", "protocol_version=2 is required"
            )
        await stream_manager.start()
        state = await stream_manager.register(
            websocket,
            client_id=str(hello.get("client_id") or ""),
            session_id=str(hello.get("session_id") or ""),
        )
        await websocket.send_json(
            {
                "type": "hello_ack",
                "protocol_version": 2,
                "stream_key": state.stream_key,
                "max_image_bytes": stream_manager.max_image_bytes,
                "max_frame_age_ms": stream_manager.max_frame_age_ms,
            }
        )
        while True:
            packet = await websocket.receive_bytes()
            frame = None
            try:
                frame = decode_frame_packet(
                    packet,
                    max_image_bytes=stream_manager.max_image_bytes,
                )
                stream_manager.offer(state, frame)
            except StreamProtocolError as exc:
                await stream_manager.send_error(
                    state,
                    exc.code,
                    str(exc),
                    False,
                    frame=frame,
                )
    except asyncio.TimeoutError:
        await websocket.send_json(
            {
                "type": "error",
                "code": "INVALID_HELLO",
                "retryable": False,
                "message": "hello timeout",
            }
        )
    except StreamProtocolError as exc:
        if state is not None:
            await stream_manager.send_error(state, exc.code, str(exc), False)
        else:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": exc.code,
                    "retryable": False,
                    "message": str(exc),
                }
            )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.exception("FaceIdentity V2 connection failed")
        if state is not None:
            await stream_manager.send_error(
                state,
                "INFERENCE_FAILED",
                f"{type(exc).__name__}: {str(exc)[:200]}",
                True,
            )
    finally:
        if state is not None:
            await stream_manager.unregister(state)


@app.get("/api/v2/status")
def v2_status() -> dict:
    return stream_manager.snapshot()


@app.post("/api/v1/identities/register", response_model=RegisterIdentityResponse)
def v1_register_identity(request: RegisterIdentityRequest) -> dict:
    try:
        if request.track_id is not None:
            result = service.register_identity(
                session_id=request.session_id,
                track_id=request.track_id,
                person_id=(request.person_id or None),
                display_name=request.display_name.strip(),
            )
        elif request.images:
            frames = []
            for image in request.images:
                frame = _decode_image_data_url(image)
                if frame is not None:
                    frames.append(frame)
            if not frames:
                raise ValueError("invalid images")
            result = service.register_identity_images(
                frames,
                person_id=(request.person_id or None),
                display_name=request.display_name.strip(),
            )
        else:
            raise ValueError("track_id or images is required")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"ok": True, **result}


@app.get("/api/v1/identities")
def v1_identities() -> dict:
    identities = []
    for identity in service.store.list_identities():
        item = dict(identity)
        item["samples"] = service.store.list_identity_samples(str(identity.get("person_id") or ""))
        identities.append(item)
    return {"identities": identities}


@app.patch("/api/v1/identities/{person_id}", response_model=IdentityResponse)
def v1_update_identity(person_id: str, request: UpdateIdentityRequest) -> dict:
    try:
        identity = service.store.update_identity(
            person_id,
            display_name=request.display_name,
            name_source=request.name_source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "identity": identity}


@app.delete("/api/v1/identities/{person_id}", response_model=IdentityResponse)
def v1_delete_identity(person_id: str) -> dict:
    try:
        identity = service.store.delete_identity(person_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "identity": identity}


@app.get("/api/v1/identities/{person_id}/samples")
def v1_identity_samples(person_id: str) -> dict:
    if service.store.get_identity(person_id) is None:
        raise HTTPException(status_code=404, detail=f"person_id={person_id} 不存在")
    return {"samples": service.store.list_identity_samples(person_id)}


@app.get("/api/v1/identities/{person_id}/samples/{sample_id}/image")
def v1_identity_sample_image(person_id: str, sample_id: str) -> Response:
    try:
        path = service.store.sample_image_path(person_id, sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/v1/sessions/{session_id}/tracks")
def v1_session_tracks(session_id: str) -> dict:
    return {"tracks": service.active_session_tracks(session_id)}


async def mjpeg_generator():
    while True:
        frame = service.latest_jpeg()
        if frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        await asyncio.sleep(0.03)


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def _decode_image_data_url(image: str) -> np.ndarray | None:
    raw = image.strip()
    if "," in raw and raw[:32].lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception:
        return None
    array = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    return frame
