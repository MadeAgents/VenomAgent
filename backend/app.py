# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Venom backend application.

Serves the water-drop frontend over HTTPS, receives browser audio/video over
WebSocket, feeds it into MainAgent through backend-owned browser I/O, and streams agent
replies back to the frontend for text display and audio playback.

Usage:
    python -m backend
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import os
import socket
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    # Bleak/WinRT needs MTA before the first BLE import, or Windows reports
    # "Thread is configured for Windows GUI but callbacks are not working."
    sys.coinit_flags = 0

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


_THIS_DIR = Path(__file__).resolve().parent
_ROOT = _THIS_DIR.parent
_FRONTEND_DIR = _ROOT / "frontend" / "water-ui"
sys.path.insert(0, str(_ROOT))

from config import load_control_config
from config import (
    embodiment_id,
    load_environment,
)

load_environment(override=False)

HOST = "0.0.0.0"
PORT = int(os.environ.get("WATER_UI_PORT", "8765"))
LOCAL_IPC_PATH = os.environ.get("VENOM_LOCAL_IPC_PATH", "/tmp/venom-adapter.sock")

from main_agent.contracts.session import SessionFeedback, SessionSettings
from config.connection_defaults import profile_policy
from config import embodiment_id, selected_device_id
from utils.observer import (
    emit_event,
)
from backend.application.event_bridge import (
    AgentEventBridge,
    mapping as _mapping,
    short_hash as _short_hash,
)
from backend.application.media_ingress import MediaIngress
from backend.application.lifecycle import AgentLifecycle
from backend.application.output_router import OutputRouter
from backend.application.session_service import SessionService
from backend.application.session_lifecycle import SessionLifecycle
from backend.protocol.session import SessionError, session_id as resolve_session_id, session_result
from backend.application.device_registry import DeviceChannelSession, device_registry
from backend.application.binding import device_bindings as bindings
from backend.application.media_admission import filter_media_package
from backend.application.local_ipc_ingress import LocalIpcIngressQueue
from backend.protocol.local_ipc import decode_audio_uplink
from backend.protocol.device import decode_media_payloads
from backend.protocol.media import (
    AudioChunk, VideoFrame, decode_websocket_video_packet, websocket_audio_chunk,
)
from backend.runtime import SUPPORTED_OUTPUT_VOICES, runtime
from backend.transports.local_ipc import LocalIpcConnection, LocalIpcServer
from backend.transports.websocket import (
    WebSocketConnectionManager,
    WebSocketIngressQueue,
)
from backend.transports.webrtc import WebRTCPeerManager
from backend.transports.http import (
    create_logs_router,
    create_media_router,
    create_system_router,
)
from backend.transports.http.media import browser_frame_stream


SUPPORTED_TTS_VOICES = {"Ethan", "Maia", "Dylan", "Peter", "Kiki", "Jada", "Nofish"}
# One registry for declarations, connections and role claims; one binding
# table resolving exclusive media roles deterministically.  Undeclared
# session traffic keeps resolving to the "default" conversation.
media_ingress = MediaIngress(
    runtime,
    admit=lambda client_id, kind: bindings.admits_input(client_id, kind),
    source_provider=bindings.input_source,
)
session_service = SessionService()
conversation_sessions = SessionLifecycle(
    lambda entry, observer: agent_lifecycle.create_session(entry, observer),
    lambda: runtime.observer,
    on_event=lambda event, generation: event_bridge.dispatch_session(event, generation),
)
websocket_connections = WebSocketConnectionManager(runtime)
webrtc_manager = WebRTCPeerManager(
    media_ingress,
    emit=lambda name, payload: _emit_event_safely(name, payload),
    on_track=lambda client_id, kind: session_service.activate(
        client_id, kind, "webrtc"
    ),
    on_close=session_service.use_websocket,
)
app = FastAPI(title="Venom Backend", version="0.1.0")
local_ipc_server: LocalIpcServer | None = None
_media_receive_markers_by_client: dict[
    str,
    dict[tuple[str, int], dict[str, Any]],
] = {}
# Adapter→backend uplink latency in ms per transport, collected from the
# adapter binary-frame paths only (browser JSON media packets are excluded
# so the report shows the transport the adapter actually uses).  Drained
# every report interval; values can go negative when clocks skew.
_media_uplink_latency_ms_by_transport: dict[str, list[float]] = {}
_UPLINK_LATENCY_TRANSPORTS = frozenset({"websocket", "local_ipc"})
_media_uplink_latency_task: asyncio.Task | None = None
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_frontend_asset_cache(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if (
        path == "/"
        or path.startswith("/js/")
        or path.startswith("/css/")
        or path.startswith("/dist/")
    ):
        response.headers["Cache-Control"] = "no-store"
    return response


def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def _ensure_cert() -> tuple[Path, Path]:
    cert_path = Path(os.environ.get("WATER_UI_SSL_CERTFILE") or _THIS_DIR / "cert.pem")
    key_path = Path(os.environ.get("WATER_UI_SSL_KEYFILE") or _THIS_DIR / "key.pem")

    from cryptography import x509
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    local_ip = _get_local_ip()
    required_ips = {ipaddress.IPv4Address("127.0.0.1")}
    if local_ip != "127.0.0.1":
        required_ips.add(ipaddress.IPv4Address(local_ip))

    if cert_path.exists() and key_path.exists():
        try:
            existing = x509.load_pem_x509_certificate(cert_path.read_bytes())
            san = existing.extensions.get_extension_for_class(
                x509.SubjectAlternativeName
            ).value
            dns_names = set(san.get_values_for_type(x509.DNSName))
            ip_addresses = set(san.get_values_for_type(x509.IPAddress))
            if (
                existing.not_valid_after_utc > datetime.now(timezone.utc)
                and "localhost" in dns_names
                and required_ips <= ip_addresses
            ):
                return cert_path, key_path
            print("[cert] 现有证书缺少本机地址或已过期，正在重新生成 ...")
        except (OSError, ValueError, x509.ExtensionNotFound):
            print("[cert] 现有证书无效，正在重新生成 ...")

    print("[cert] 正在生成自签名 TLS 证书 ...")

    key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048, backend=default_backend()
    )
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Water-UI Dev"),
            x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
        ]
    )
    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    if local_ip != "127.0.0.1":
        san_entries.append(x509.IPAddress(ipaddress.IPv4Address(local_ip)))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.now(timezone.utc))
        .not_valid_after(datetime.now(timezone.utc) + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256(), default_backend())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print(f"[cert] 证书已保存: {cert_path}")
    return cert_path, key_path


def _emit_event_safely(event_type: str, payload: dict[str, Any]) -> None:
    try:
        # Socket tasks outlive individual agent sessions. Do not inherit a
        # retired SessionObserver and silently lose video/uplink diagnostics.
        emit_event("water_ui", event_type, payload, observer=runtime.observer)
    except Exception:
        pass


output_router = OutputRouter(
    runtime,
    websocket_connections,
    webrtc_manager,
    emit=_emit_event_safely,
    is_device_client=device_registry.is_device,
    browser_playback_enabled=lambda: runtime.browser_playback_enabled,
    device_output_allowed=bindings.is_output_primary,
    has_registered_devices=bindings.has_registered_devices,
    sessions=conversation_sessions,
    primary_for_session=lambda client_id, sid: bindings.is_output_primary(client_id, session_id=sid),
)
def _on_binding_event(name: str, payload: dict[str, Any]) -> None:
    _emit_event_safely(name, payload)
    if name != "binding_changed":
        return
    entry = conversation_sessions.entries.get(payload["session_id"])
    capture = entry.capture if entry else runtime.capture_input if payload["session_id"] == "default" else None
    if capture is not None and hasattr(capture, "set_bindings"):
        capture.set_bindings(payload)


bindings._emit = _on_binding_event


async def _send_json(ws: WebSocket, payload: dict[str, Any]) -> None:
    await output_router.send_json(ws, payload)


async def _broadcast(payload: dict[str, Any]) -> None:
    await output_router.broadcast(payload)


def _empty_mission_state() -> dict[str, Any]:
    return {"schema_version": 5, "missions": []}


def _mission_state_snapshot() -> dict[str, Any]:
    if runtime.agent_session is None:
        return _empty_mission_state()
    try:
        return runtime.agent_session.snapshot()["missions"]
    except Exception:
        return _empty_mission_state()


def _status_payload(*, include_perception: bool = False) -> dict[str, Any]:
    agent_state = runtime.agent_session.snapshot(include_perception=include_perception) if runtime.agent_session else {}
    settings = agent_state.get("settings", {})
    brain_models = {
        "vl": {
            "provider": runtime.brain_config.vl.provider,
            "model": runtime.brain_config.vl.model,
        },
    }
    selected_brain_model = brain_models.get(runtime.model_type, brain_models["vl"])
    thinking_enabled: bool = False
    thinking_proactive_enabled: bool = False
    thinking_effort: str = ""
    thinking_budget: int | None = None
    proactive_enabled: bool = runtime.proactive_enabled
    if runtime.agent_session is not None:
        thinking_enabled = settings["thinking_enabled"]
        thinking_proactive_enabled = settings["thinking_proactive_enabled"]
        thinking_effort = settings["thinking_effort"]
        thinking_budget = settings["thinking_budget"]
        proactive_enabled = settings["proactive_enabled"]

    payload: dict[str, Any] = {
        "type": "status",
        "server_pid": os.getpid(),
        "service_instance_id": os.environ.get("VENOM_SERVICE_INSTANCE_ID", ""),
        "running": runtime.running,
        "session_protocol": 1,
        "proactive_enabled": proactive_enabled,
        "vad_threshold": runtime.vad_threshold,
        "silence_detection_enabled": runtime.silence_detection_enabled,
        "silence_rms_threshold": runtime.silence_rms_threshold,
        "output_voice": runtime.output_voice,
        "use_tts": runtime.use_tts,
        "model_type": runtime.model_type,
        "brain_provider": selected_brain_model["provider"],
        "brain_model": selected_brain_model["model"],
        "brain_models": brain_models,
        "thinking_enabled": thinking_enabled,
        "thinking_proactive_enabled": thinking_proactive_enabled,
        "thinking_effort": thinking_effort,
        "thinking_budget": thinking_budget,
        "mission_state": _mission_state_snapshot(),
        "water_ui_camera_fps": runtime.water_ui_camera_fps,
        "water_ui_upload_fps": runtime.water_ui_upload_fps,
        "face_id_fps": runtime.face_id_fps,
        "brain_visual_fps": runtime.brain_visual_fps,
        "robot_scene_enabled": bool(profile_policy(embodiment_id()).get("robot_scene")),
        "embodiment_identity": (
            runtime.agent_bindings.identity
            if runtime.agent_bindings is not None
            else embodiment_id()
        ),
        "capture_source": _effective_video_source(),
        "video_source": _effective_video_source(),
        "audio_source": agent_lifecycle.effective_audio_source(),
        "browser_playback_enabled": runtime.browser_playback_enabled,
        "tts_provider": load_control_config().tts.provider,
        "media_transports": [
            "websocket",
            *(["webrtc"] if webrtc_manager.available else []),
        ],
        "webrtc_available": webrtc_manager.available,
        "media_ingress": media_ingress.snapshot(),
        "output_router": output_router.snapshot(),
    }
    if runtime.agent_session is not None:
        payload["camera_control"] = agent_state["camera_control"]
        payload["control"] = agent_state["control"]
        payload["agent_runtime"] = agent_state["runtime"]
        payload["asr_enabled"] = settings["asr_enabled"]
    else:
        payload["camera_control"] = {"enabled": False, "busy": False}
        payload["control"] = {
            "state": "stopped",
            "closed": True,
            "inflight_count": 0,
            "counts": {},
            "last_error": "",
        }
        payload["asr_enabled"] = runtime.asr_enabled
    wonderbot = _wonderbot_status()
    if wonderbot is not None:
        payload["wonderbot"] = wonderbot
    payload["device"] = device_registry.media_snapshot()
    payload["sdk_channels"] = device_registry.declaration_snapshot()
    payload["devices"] = payload["sdk_channels"]
    payload["bindings"] = bindings.snapshot()
    payload["device_registry"] = device_registry.snapshot()
    if include_perception:
        payload["embodiment"] = runtime.agent_bindings.snapshot() if runtime.agent_bindings is not None else None
        payload["capture"] = (
            agent_state["perception"]
            if runtime.agent_session is not None
            else None
        )
    return payload


def _wonderbot_status():
    capture = runtime.capture_input
    return getattr(capture, "_body_state_raw", None) if capture else None


event_bridge = AgentEventBridge(
    runtime,
    output_router,
    emit=_emit_event_safely,
    mission_state_snapshot=_mission_state_snapshot,
)


async def _dispatch_agent_event(ev: dict[str, Any]) -> None:
    await event_bridge.dispatch(ev)


async def _observe_agent_events() -> None:
    await event_bridge.observe()


agent_lifecycle = AgentLifecycle(
    runtime,
    observe_events=_observe_agent_events,
    close_transports=webrtc_manager.close_all,
    sessions=conversation_sessions,
)
agent_lifecycle_lock = asyncio.Lock()
agent_lifecycle_tasks: set[asyncio.Task[None]] = set()


async def _rebuild_for_sdk_declaration(sdk_id: str) -> None:
    """Declaration changed while running: restart so frozen tools/prompts refresh."""
    async with agent_lifecycle_lock:
        await agent_lifecycle.rebuild_from_declaration(sdk_id)


device_registry.set_rebuild_handler(_rebuild_for_sdk_declaration)


async def _run_pipeline() -> None:
    await agent_lifecycle.run()


def _effective_video_source() -> str:
    return agent_lifecycle.effective_video_source()


async def _resolve_agent_bindings(
    selected: str,
    *,
    observer: Any,
) -> AgentBindings:
    return await agent_lifecycle.resolve_agent_bindings(
        selected,
        observer=observer,
    )


async def start_pipeline() -> None:
    async with agent_lifecycle_lock:
        await agent_lifecycle.start()


async def _start_agent_lifecycle() -> str:
    requested_at = time.perf_counter()
    requested_ms = int(time.time() * 1000)
    async with agent_lifecycle_lock:
        if runtime.running:
            return "already_running"
        lock_wait_ms = (time.perf_counter() - requested_at) * 1000
        await agent_lifecycle.start(requested_timestamp_ms=requested_ms, lock_wait_ms=lock_wait_ms)
        from utils.telemetry import lifecycle_stage, record_event
        with lifecycle_stage("backend.startup.broadcast_ready", session_id="default"):
            await _broadcast(_status_payload())
        record_event("backend.start_response_ready", {"component": "backend", "session_id": "default",
            "duration_ms": round((time.perf_counter() - requested_at) * 1000, 3),
            "lock_wait_ms": round(lock_wait_ms, 3), "requested_timestamp_ms": requested_ms})
        return "started"


async def _stop_agent_lifecycle() -> str:
    async with agent_lifecycle_lock:
        if not runtime.running:
            return "already_stopped"
        await _stop_pipeline(close_clients=False)
        await _broadcast(_status_payload())
        return "stopped"


@app.on_event("startup")
async def _patch_loop_exception_handler() -> None:
    """Suppress ConnectionResetError on Windows Proactor event loop.

    When a browser client disconnects abruptly (tab close, refresh, network
    drop), the underlying TCP socket is RST by the remote host.  Windows'
    ProactorEventLoop calls shutdown() on the socket during connection-lost
    cleanup, which raises ConnectionResetError because the socket is already
    in a broken state.  This exception fires inside an asyncio internal
    callback and cannot be caught by try/except WebSocketDisconnect.
    """
    loop = asyncio.get_running_loop()

    from utils.asyncio_diagnostics import configure_event_loop_diagnostics

    configure_event_loop_diagnostics(loop)

    def _ignore_conn_reset(loop: asyncio.AbstractEventLoop, context: dict) -> None:
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError):
            return  # silently ignore; the transport is already tearing down
        loop.default_exception_handler(context)

    loop.set_exception_handler(_ignore_conn_reset)
    await media_ingress.start()
    await _start_local_ipc_server()
    global _media_uplink_latency_task
    _media_uplink_latency_task = asyncio.create_task(
        _report_media_uplink_latency(), name="media-uplink-latency-report"
    )


async def _start_local_ipc_server() -> None:
    global local_ipc_server
    enabled = os.environ.get("VENOM_LOCAL_IPC_ENABLED", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return
    local_ipc_server = LocalIpcServer(LOCAL_IPC_PATH, _serve_local_ipc_connection)
    try:
        await local_ipc_server.start()
    except Exception as exc:
        # Local deployments retain their configured loopback-WSS fallback.
        local_ipc_server = None
        print(f"[local_ipc] startup failed; adapter will use WSS fallback: {exc}", flush=True)




@app.on_event("shutdown")
async def stop_pipeline() -> None:
    global local_ipc_server, _media_uplink_latency_task
    if local_ipc_server is not None:
        await local_ipc_server.stop()
        local_ipc_server = None
    if _media_uplink_latency_task is not None:
        _media_uplink_latency_task.cancel()
        _media_uplink_latency_task = None
    await media_ingress.stop()
    await _stop_pipeline(close_clients=True)
    await output_router.stop()
    await websocket_connections.stop()


async def _stop_pipeline(*, close_clients: bool = False) -> None:
    await agent_lifecycle.stop(close_clients=close_clients)


async def index() -> FileResponse:
    return FileResponse(_FRONTEND_DIR / "index.html")


async def status() -> JSONResponse:
    return JSONResponse(_status_payload(include_perception=True))


def _browser_frame_stream():
    """Compatibility wrapper for callers of the former monolithic server."""
    return browser_frame_stream(
        runtime,
        effective_video_source=_effective_video_source,
    )


async def start_agent() -> JSONResponse:
    print("[http] POST /start", flush=True)
    return JSONResponse({"status": await _start_agent_lifecycle()})


async def stop_agent() -> JSONResponse:
    print("[http] POST /stop", flush=True)
    return JSONResponse({"status": await _stop_agent_lifecycle()})


def _config_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _set_proactive_enabled(value: Any) -> None:
    runtime.proactive_enabled = _config_bool(value)
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(proactive_enabled=runtime.proactive_enabled))


def _set_output_voice(value: Any) -> None:
    voice = str(value or "").strip()
    if voice not in SUPPORTED_OUTPUT_VOICES:
        return
    runtime.output_voice = voice
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(output_voice=voice))


def _set_vad_threshold(value: Any) -> None:
    runtime.vad_threshold = max(0.0, min(1.0, float(value)))
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(vad_threshold=runtime.vad_threshold))


def _set_silence_detection_enabled(value: Any) -> None:
    runtime.silence_detection_enabled = _config_bool(value)


def _set_silence_rms_threshold(value: Any) -> None:
    runtime.silence_rms_threshold = max(0.0, min(0.1, float(value)))


def _set_use_tts(value: Any) -> None:
    runtime.use_tts = _config_bool(value)
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(use_tts=runtime.use_tts))


def _set_model_type(value: Any) -> None:
    model_type = str(value or "").strip().lower()
    if model_type != "vl":
        return
    runtime.model_type = model_type
    runtime.use_tts = True
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(use_tts=True))


def _set_thinking_enabled(value: Any) -> None:
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(thinking_enabled=bool(value)))


def _set_thinking_proactive_enabled(value: Any) -> None:
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(thinking_proactive_enabled=bool(value)))


def _set_thinking_effort(value: Any) -> None:
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(thinking_effort=str(value)))


def _set_thinking_budget(value: Any) -> None:
    if runtime.agent_session is not None:
        runtime.agent_session.configure(SessionSettings(thinking_budget=int(value)))


_CONFIG_UPDATERS = {
    "proactive_enabled": _set_proactive_enabled,
    "output_voice": _set_output_voice,
    "vad_threshold": _set_vad_threshold,
    "silence_detection_enabled": _set_silence_detection_enabled,
    "silence_rms_threshold": _set_silence_rms_threshold,
    "use_tts": _set_use_tts,
    "model_type": _set_model_type,
    "thinking_enabled": _set_thinking_enabled,
    "thinking_proactive_enabled": _set_thinking_proactive_enabled,
    "thinking_effort": _set_thinking_effort,
    "thinking_budget": _set_thinking_budget,
}


async def update_config(body: dict[str, Any]) -> JSONResponse:
    print(f"[http] POST /config {body}", flush=True)
    for name, updater in _CONFIG_UPDATERS.items():
        if name in body:
            updater(body[name])
            if name in SessionSettings.__dataclass_fields__:
                value = getattr(runtime, name, body[name])
                for entry in list(conversation_sessions.entries.values()):
                    if entry.state == "active" and entry.session_id != "default":
                        entry.session.configure(SessionSettings(**{name: value}))
            if name in {"use_tts", "asr_enabled", "proactive_enabled"}:
                for entry in conversation_sessions.entries.values():
                    if entry.state == "active":
                        setattr(entry, name, getattr(runtime, name))

    payload = _status_payload()
    await _broadcast(payload)
    return JSONResponse(payload)


def _connect_ws(ws: Any, *, transport: str = "websocket") -> str:
    client_id = websocket_connections.connect(ws)
    session_service.connect(client_id)
    device_registry.register_browser(ws, client_id, transport=transport)
    _emit_event_safely("ws_client_connect", {
        "client_id": client_id,
        "client_count": len(runtime.clients),
        "transport": transport,
    })
    print(f"[{_now_str()}] {transport} connected {client_id}", flush=True)
    return client_id


async def _receive_ws_package(ws: Any) -> dict[str, Any] | bytes | None:
    receive_package = getattr(ws, "receive_package", None)
    if callable(receive_package):
        return await receive_package()
    return await websocket_connections.receive(ws)


def _record_media_receive(
    client_id: str,
    *,
    kind: str,
    source_ts_ms: int,
    received_ns: int,
    transport: str,
) -> None:
    markers = _media_receive_markers_by_client.setdefault(client_id, {})
    key = (str(kind), int(source_ts_ms))
    markers[key] = {
        "kind": kind,
        "source_ts_ms": int(source_ts_ms),
        "received_ns": int(received_ns),
        "transport": transport,
    }
    # Bound diagnostics even if a client streams without probing.
    while len(markers) > 256:
        markers.pop(next(iter(markers)))


def _collect_uplink_latency_sample(
    transport: str,
    *,
    source_ts_ms: int,
    received_ns: int,
) -> None:
    """Accumulate one adapter uplink latency sample for the 5s console report."""

    if transport not in _UPLINK_LATENCY_TRANSPORTS:
        return
    _media_uplink_latency_ms_by_transport.setdefault(transport, []).append(
        received_ns / 1_000_000.0 - source_ts_ms
    )


async def _report_media_uplink_latency(interval_s: float = 5.0) -> None:
    """Console-report average adapter→backend media uplink latency."""

    while True:
        await asyncio.sleep(interval_s)
        for transport in sorted(_media_uplink_latency_ms_by_transport):
            samples = _media_uplink_latency_ms_by_transport[transport]
            _media_uplink_latency_ms_by_transport[transport] = []
            if not samples:
                continue
            print(
                f"[{_now_str()}] media uplink latency {transport}: "
                f"avg={sum(samples) / len(samples):.1f}ms "
                f"min={min(samples):.1f}ms max={max(samples):.1f}ms "
                f"n={len(samples)}",
                flush=True,
            )


def _record_local_ipc_wire_receive(client_id: str, package: Any) -> None:
    """Mark the instant a complete local media frame leaves the socket reader."""

    if not isinstance(package, bytes) or len(package) < 9:
        return
    kind = {0x01: "video", 0x02: "audio"}.get(package[0])
    if kind is None:
        return
    source_ts_ms = int.from_bytes(package[1:9], "big")
    received_ns = time.time_ns()
    _record_media_receive(
        client_id,
        kind=kind,
        source_ts_ms=source_ts_ms,
        received_ns=received_ns,
        transport="local_ipc",
    )
    _collect_uplink_latency_sample(
        "local_ipc", source_ts_ms=source_ts_ms, received_ns=received_ns
    )


async def _handle_binary_frame(
    client_id: str,
    payload: bytes,
    *,
    transport: str = "websocket",
    received_ns: int | None = None,
) -> None:
    if websocket_connections.is_retired(client_id):
        return
    # The /ws reader stamps wire arrival when present; local IPC stamps its
    # own wire markers in its reader, so the fallback preserves that split.
    if received_ns is None:
        received_ns = time.time_ns()
    if runtime.capture_input is None:
        return
    is_device = device_registry.is_device(client_id)
    audio = decode_audio_uplink(payload) if transport == "local_ipc" else None
    if audio is not None:
        if transport != "local_ipc":
            _record_media_receive(
                client_id,
                kind="audio",
                source_ts_ms=audio.source_ts_ms,
                received_ns=received_ns,
                transport=transport,
            )
        if not is_device and not session_service.accepts(client_id, "audio", transport):
            return
        _emit_event_safely("ws_media_packet", {
            "client_id": client_id,
            "session_id": str(getattr(runtime.capture_input, "source_id", "") or ""),
            "source_ts": audio.source_ts_ms,
            "image_source_ts": 0,
            "image_age_ms": 0,
            "image_bytes": 0,
            "audio_bytes": len(audio.data),
            "has_audio": True,
            "has_image": False,
            "transport": transport,
        })
        chunk = AudioChunk(
            audio.data,
            audio.sample_rate,
            audio.source_ts_ms,
            transport,
        )
        if media_ingress.offer_audio(client_id, chunk):
            count = int(media_ingress.snapshot()["audio_packets_offered"])
            if count == 1 or count % 50 == 0:
                print(
                    f"[{_now_str()}] adapter IPC audio chunks={count} "
                    f"pcm={len(audio.data)}B rate={audio.sample_rate} ({client_id})",
                    flush=True,
                )
        return
    if not is_device and not session_service.accepts(client_id, "video", transport):
        return
    frame = decode_websocket_video_packet(payload)
    if frame is None:
        return
    if transport != "local_ipc":
        _record_media_receive(
            client_id,
            kind="video",
            source_ts_ms=frame.source_ts_ms,
            received_ns=received_ns,
            transport=transport,
        )
        _collect_uplink_latency_sample(
            transport, source_ts_ms=frame.source_ts_ms, received_ns=received_ns
        )
    if transport != frame.transport:
        frame = VideoFrame(frame.data, frame.source_ts_ms, transport)
    _emit_event_safely("ws_media_packet", {
        "client_id": client_id,
        "session_id": str(getattr(runtime.capture_input, "source_id", "") or ""),
        "source_ts": frame.source_ts_ms,
        "image_source_ts": frame.source_ts_ms,
        "image_age_ms": 0,
        "image_bytes": len(frame.data),
        "audio_bytes": 0,
        "has_audio": False,
        "has_image": True,
        "transport": frame.transport,
    })
    if media_ingress.offer_video(client_id, frame):
        frames_received = int(media_ingress.snapshot()["video_frames_offered"])
        if frames_received == 1 or frames_received % 250 == 0:
            print(
                f"[{_now_str()}] adapter video frames={frames_received} "
                f"jpeg={len(frame.data)}B transport={transport} ({client_id})",
                flush=True,
            )


async def _handle_agent_audio_status(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del count
    entry = pkg.get("_session_entry")
    if not bindings.is_output_primary(client_id, session_id=entry.session_id if entry else "default"):
        return
    agent = entry.session if entry else runtime.agent_session
    capture = entry.capture if entry else runtime.capture_input
    if agent is None:
        return
    action = str(pkg.get("action") or "")
    speech_id = str(pkg.get("playback_id") or "")
    set_speaker_playing = getattr(capture, "set_speaker_playing", None)
    if callable(set_speaker_playing):
        set_speaker_playing(action == "started", playback_id=speech_id)
    text = str(pkg.get("text") or "")
    error = str(pkg.get("error") or "")
    _emit_event_safely("ws_audio_status", {
        "client_id": client_id,
        "action": action,
        "playback_id": speech_id,
        "browser_source_ts": pkg.get("source_ts"),
        "text": text,
        "text_hash": _short_hash(text),
        "error": error,
    })
    if action == "started":
        await agent.feedback(SessionFeedback("playback", {"state": "started", "text": text, "output_id": speech_id}))
    elif action in {"ended", "stopped", "error"}:
        await agent.feedback(SessionFeedback("playback", {"state": action, "output_id": speech_id}))


async def _handle_microphone_status(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del count
    entry = pkg.get("_session_entry")
    if not bindings.admits_input(client_id, "audio", session_id=entry.session_id if entry else "default"):
        return
    state = str(pkg.get("state") or "")
    if entry is not None and entry.session_id != "default":
        entry.capture.submit_microphone_status(state, source_ts=int(pkg.get("source_ts") or time.time() * 1000))
        return
    _emit_event_safely("ws_microphone_status", {
        "client_id": client_id,
        "state": state,
        "browser_source_ts": pkg.get("source_ts"),
    })
    media_ingress.offer_microphone_status(
        client_id,
        state,
        source_ts_ms=int(pkg.get("source_ts") or 0),
        reason=f"microphone_{state}",
    )


async def _handle_priority_speech(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del count
    entry = pkg.get("_session_entry")
    if not bindings.admits_input(client_id, "audio", session_id=entry.session_id if entry else "default"):
        return
    agent = entry.session if entry else runtime.agent_session
    capture = entry.capture if entry else runtime.capture_input
    if agent is None:
        return
    action = str(pkg.get("action") or "").strip()
    capture_id = str(pkg.get("capture_id") or "").strip()
    client_session_id = str(pkg.get("session_id") or "")
    capture_session_id = str(
        getattr(capture, "source_id", "") or ""
    )
    # PriorityGate must use the same session key as media/ASR.  The browser's
    # random SESSION_ID identifies the websocket client, while BrowserCapturePort
    # owns the perception session (normally ``water-ui``).
    session_id = capture_session_id or client_session_id or "water-ui"
    if action not in {"start", "end"} or not capture_id:
        return
    received_at_ms = int(time.time() * 1000)
    _emit_event_safely("ws_priority_speech", {
        "client_id": client_id,
        "session_id": session_id,
        "client_session_id": client_session_id,
        "capture_id": capture_id,
        "action": action,
        "browser_source_ts": pkg.get("source_ts"),
        "received_at_ms": received_at_ms,
    })
    await agent.feedback(SessionFeedback("priority_speech", {
        "action": action, "capture_id": capture_id,
        "timestamp_ms": int(pkg.get("source_ts") or received_at_ms),
        "expect_final": pkg.get("expect_final") is not False,
    }))



def _client_socket(client_id: str) -> WebSocket | None:
    for ws, connected_id in runtime.client_ids.items():
        if connected_id == client_id:
            return ws
    return None


def _submit_agent_feedback(kind: str, payload: dict[str, Any]) -> None:
    session = runtime.agent_session
    if session is None:
        return
    async def deliver():
        try:
            await session.feedback(SessionFeedback(kind, payload))
        except Exception as exc:
            _emit_event_safely("runtime_state_report_failed", {
                "key": str(payload.get("key") or "runtime"), "error": f"{type(exc).__name__}: {exc}"})
    asyncio.create_task(deliver(), name="agent-feedback")


def _report_agent_state(**payload: Any) -> None:
    _submit_agent_feedback("runtime_state", payload)


def _resolve_agent_state(**payload: Any) -> None:
    _submit_agent_feedback("runtime_resolved", payload)


def _register_device_media(pkg: dict[str, Any], client_id: str) -> str:
    info = {
        "device_id": str(pkg.get("device_id") or ""),
        "sdk_id": str(pkg.get("sdk_id") or ""),
        "protocol": str(pkg.get("protocol") or "legacy"),
        "session_id": str(pkg.get("session_id") or ""),
        "caps": pkg.get("caps") if isinstance(pkg.get("caps"), dict) else {},
        "transport": str(
            getattr(_client_socket(client_id), "transport_name", "websocket")
        ),
    }
    device_id, replaced = device_registry.register_media(
        _client_socket(client_id), client_id, info
    )
    # Device media always belongs to the physical runtime, even if this socket
    # previously opened a browser conversation before identifying itself.
    conversation_sessions.disconnect(client_id)
    for old_socket in replaced:
        output_router.disconnect(old_socket)
        websocket_connections.retire(
            old_socket,
            code=4009,
            reason=f"device {device_id} connected through a newer adapter",
        )
    return device_id


def _prepare_media_package(package: Any, client_id: str) -> Any:
    """Apply identity changes and admission in reader order, before buffering."""
    if isinstance(package, dict) and package.get("type") in {"media_hello", "device_hello"}:
        _register_device_media(package, client_id)
        return {**package, "_media_registered": True}
    connection = device_registry.media_connection(client_id)
    if not connection:
        return package
    if isinstance(package, dict) and package.get("type") == "session_open" and connection.implicit:
        try:
            sid = resolve_session_id(package)
        except SessionError:
            return package
        # Scope only the transport candidate here. SessionLifecycle remains
        # responsible for validating/opening the actual Agent conversation.
        pending = _ingress_sessions.setdefault(client_id, set())
        pending.add(sid)
        device_registry.set_sessions(client_id, pending)
        bindings.for_session(sid)
        return package
    sid = "default"
    if isinstance(package, dict) and connection.implicit:
        requested = package.get("session_id")
        if isinstance(requested, str) and requested in connection.sessions:
            sid = requested
        elif "default" not in connection.sessions:
            return package  # preserve SessionLifecycle's explicit error reply
    return filter_media_package(package, client_id, bindings, session_id=sid)


_ingress_sessions: dict[str, set[str]] = {}


async def _handle_device_hello(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del count
    device_id = (device_registry.media_device_id(client_id) if pkg.get("_media_registered")
                 else _register_device_media(pkg, client_id))
    print(f"[{_now_str()}] media hello {device_id} (client {client_id})", flush=True)
    _emit_event_safely("device_link_connected", {
        "client_id": client_id,
        "device_id": device_id,
    })
    _resolve_agent_state(
        key="device_link",
        status="recovered",
        reason="device_reconnected",
        message=f"设备连接已恢复：{device_id}",
    )
    ws = _client_socket(client_id)
    if ws is not None:
        await _send_json(ws, _status_payload())


async def _handle_latency_probe(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    """Acknowledge that all earlier packages on this media stream were handled.

    Both WebSocket and local IPC preserve package order before dispatching
    here.  A client can therefore send one media packet followed by this
    probe and treat the acknowledgement as the media-ingress completion
    boundary.  The probe is diagnostic only and never enters the Agent.
    """

    del count
    ws = _client_socket(client_id)
    if ws is None:
        return
    expected_kind = str(pkg.get("media_kind") or "")[:16]
    expected_source_ts = int(pkg.get("source_ts") or 0)
    markers = _media_receive_markers_by_client.get(client_id) or {}
    marker = markers.pop((expected_kind, expected_source_ts), {})
    media_match = bool(marker)
    result = {
        "type": "latency_probe_ack",
        "probe_id": str(pkg.get("probe_id") or "")[:128],
        "media_kind": expected_kind,
        "source_ts": expected_source_ts,
        "source_ts_ns": int(pkg.get("source_ts_ns") or 0),
        "media_received_ns": int(marker.get("received_ns") or 0),
        "media_match": media_match,
        "transport": str(getattr(ws, "transport_name", "websocket")),
        "media_ingress_available": media_ingress.available,
    }
    # This response marks media ingress only; it is not an Agent result.
    result["server_ack_send_ns"] = time.time_ns()
    await _send_json(ws, result)


async def _handle_clock_probe(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    """Return NTP-style receive/send timestamps for one-way latency metrics."""

    del count
    received_ns = time.time_ns()
    ws = _client_socket(client_id)
    if ws is None:
        return
    result = {
        "type": "clock_probe_ack",
        "probe_id": str(pkg.get("probe_id") or "")[:128],
        "client_send_ns": int(pkg.get("client_send_ns") or 0),
        "server_receive_ns": received_ns,
    }
    result["server_send_ns"] = time.time_ns()
    await _send_json(ws, result)


async def _handle_agent_lifecycle(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del count
    ws = _client_socket(client_id)
    if ws is None:
        return
    request_id = str(pkg.get("request_id") or "")
    action = str(pkg.get("action") or "").strip().lower()
    result: dict[str, Any] = {
        "type": "agent_lifecycle_result",
        "request_id": request_id,
        "action": action,
        "ok": False,
    }
    if not device_registry.is_device(client_id):
        result["error"] = "agent lifecycle commands require a registered device"
        await _send_json(ws, result)
        return
    task = asyncio.create_task(
        _execute_agent_lifecycle(ws, client_id, action, result),
        name=f"adapter-agent-{action or 'invalid'}",
    )
    agent_lifecycle_tasks.add(task)
    task.add_done_callback(agent_lifecycle_tasks.discard)


async def _execute_agent_lifecycle(
    ws: WebSocket,
    client_id: str,
    action: str,
    result: dict[str, Any],
) -> None:
    """Run lifecycle work without blocking this device's receive loop."""
    try:
        if action == "start":
            status_value = await _start_agent_lifecycle()
        elif action == "stop":
            status_value = await _stop_agent_lifecycle()
        else:
            raise ValueError(f"unsupported agent lifecycle action: {action or '<empty>'}")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(
            f"[{_now_str()}] adapter agent {action or '?'} failed: {result['error']}",
            flush=True,
        )
    else:
        result.update({"ok": True, "status": status_value})
        print(
            f"[{_now_str()}] adapter agent {action}: {status_value} ({client_id})",
            flush=True,
        )
    try:
        await _send_json(ws, result)
    except Exception as exc:
        print(
            f"[{_now_str()}] adapter lifecycle result send failed: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )




async def _handle_webrtc_offer(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del count
    ws = _client_socket(client_id)
    if ws is None:
        return
    try:
        answer = await webrtc_manager.accept_offer(
            client_id,
            sdp=str(pkg.get("sdp") or ""),
            sdp_type=str(pkg.get("sdp_type") or "offer"),
        )
        answer["session_id"] = str(pkg.get("session_id") or client_id)
        await _send_json(ws, answer)
    except Exception as exc:
        await _send_json(ws, {
            "type": "webrtc_error",
            "operation": "offer",
            "message": str(exc),
        })


async def _handle_webrtc_ice_candidate(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del count
    ws = _client_socket(client_id)
    if ws is None:
        return
    try:
        await webrtc_manager.add_ice_candidate(client_id, pkg.get("candidate"))
    except Exception as exc:
        await _send_json(ws, {
            "type": "webrtc_error",
            "operation": "ice_candidate",
            "message": str(exc),
        })


async def _handle_webrtc_close(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    del pkg, count
    await webrtc_manager.close(client_id)
    session_service.use_websocket(client_id)


def _apply_media_settings(pkg: dict[str, Any]) -> None:
    if "silence_detection_enabled" in pkg:
        runtime.silence_detection_enabled = _config_bool(pkg["silence_detection_enabled"])
    if "silence_rms_threshold" in pkg:
        _set_silence_rms_threshold(pkg["silence_rms_threshold"])


def _emit_media_packet_event(
    pkg: dict[str, Any],
    client_id: str,
    source_ts: int,
    image_bytes: bytes,
    audio_bytes: bytes,
) -> None:
    image_source_ts = int(pkg.get("image_source_ts") or source_ts)
    _emit_event_safely("ws_media_packet", {
        "client_id": client_id,
        "session_id": str(pkg.get("session_id") or ""),
        "source_ts": source_ts,
        "image_source_ts": image_source_ts if image_bytes else 0,
        "image_age_ms": max(0, source_ts - image_source_ts) if image_bytes else 0,
        "audio_source_ts": int(pkg.get("audio_source_ts") or source_ts) if audio_bytes else 0,
        "image_bytes": len(image_bytes),
        "audio_bytes": len(audio_bytes),
        "has_audio": bool(audio_bytes),
        "has_image": bool(image_bytes),
    })


def _normalize_body_state(value: Any) -> str | dict[str, Any]:
    """Accept object snapshots and pre-serialized JSON strings alike.

    Some adapters serialize the snapshot before putting it on the wire;
    parse it here so embodiment capture ports only ever see ``dict | text``.
    """
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                return parsed
        return text
    if isinstance(value, dict):
        return value
    return str(value or "").strip()


def _filter_browser_motion_interactions(interactions: Any) -> list[Any]:
    """Apply interaction filtering declared by the deployment profile."""
    if not isinstance(interactions, list):
        return []
    ignored_gestures = profile_policy(embodiment_id()).get("ignored_motion_gestures", ())
    if not ignored_gestures:
        return interactions
    return [
        item
        for item in interactions
        if not (
            isinstance(item, dict)
            and str(item.get("gesture") or "") in ignored_gestures
        )
    ]


async def _feed_media_packet(
    capture_input: Any,
    pkg: dict[str, Any],
    source_ts: int,
    image_bytes: bytes,
    audio_bytes: bytes,
    interactions: list[Any],
) -> None:
    client_id = str(pkg.get("client_id") or "")
    entry = pkg.get("_session_entry")
    sid = entry.session_id if entry else "default"
    if image_bytes and not bindings.admits_input(client_id, "image", session_id=sid):
        image_bytes = b""
    if audio_bytes and not bindings.admits_input(client_id, "audio", session_id=sid):
        audio_bytes = b""
    if image_bytes:
        now = time.monotonic()
        previous = getattr(runtime, "device_context_at", 0.0)
        if now - previous >= 0.3:
            runtime.device_context_at = now
            await device_registry.send_context({"protocol": "venom-device/1", "type": "device_context",
                "image": base64.b64encode(image_bytes).decode("ascii"), "source_ts": source_ts,
                "missions": runtime.agent_session.snapshot()["missions"] if runtime.agent_session else {},
                "tasks": runtime.agent_session.snapshot()["tasks"] if runtime.agent_session else []}, exclude_client=client_id)
    body_state = _normalize_body_state(pkg.get("body_state"))
    # Only the connected device channel may contribute authoritative location.
    if body_state and device_registry.is_device(str(pkg.get("client_id") or "")):
        registered = device_registry.media_info(str(pkg.get("client_id") or ""))
        navigation = getattr(capture_input, "submit_navigation_state", None)
        if callable(navigation):
            navigation(body_state, device_id=str(registered.get("device_id") or ""), source_ts_ms=source_ts)
        execution = getattr(capture_input, "submit_execution_state", None)
        if callable(execution):
            # Resolve legacy control/media identity at the registration boundary.
            execution(body_state, device_id=device_registry.control_device_id_for(client_id),
                      connection_id=str(registered.get("connection_id") or ""),
                      source_ts_ms=int(pkg.get("source_ts") or 0))
    if body_state:
        submit_state = getattr(capture_input, "submit_body_state", None)
        if not callable(submit_state):
            entry = pkg.get("_session_entry")
            _emit_event_safely("body_state_rejected", {
                "client_id": str(pkg.get("client_id") or ""),
                "client_session_id": pkg.get("session_id"),
                "session_id": entry.session_id if entry else "default",
                "capture_type": type(capture_input).__name__,
                "reason": "unsupported_capture",
            })
        elif capture_input is runtime.capture_input:
            media_ingress.submit_body_state(
                str(pkg.get("client_id") or "websocket"),
                body_state,
                source_ts_ms=source_ts,
                device_id=str(device_registry.media_device_id(client_id) or client_id),
            )
        else:
            submit_state(body_state, source_ts=source_ts)
    if image_bytes:
        image_source_ts = int(pkg.get("image_source_ts") or source_ts)
        if capture_input is runtime.capture_input:
            media_ingress.offer_video(
                str(pkg.get("client_id") or "websocket"),
                VideoFrame(image_bytes, image_source_ts, "websocket"),
            )
        else:
            feed_role = getattr(capture_input, "feed_role_image", None)
            if callable(feed_role):
                feed_role(image_bytes, image_source_ts,
                          source=bindings.input_source(client_id, "image", session_id=sid))
            else:
                capture_input.feed_jpeg_frame(image_bytes, image_source_ts)
    if audio_bytes:
        chunk = websocket_audio_chunk(pkg, audio_bytes, source_ts)
        if capture_input is runtime.capture_input:
            media_ingress.offer_audio(
                str(pkg.get("client_id") or "websocket"),
                chunk,
            )
        else:
            await capture_input.submit_audio_frame(
                audio_bytes,
                sample_rate=chunk.sample_rate,
                source_ts=chunk.source_ts_ms,
                **({"metadata": bindings.input_source(client_id, "audio", session_id=sid)}
                   if getattr(capture_input, "supports_audio_timing", False) else {}),
            )
    if interactions:
        if capture_input is runtime.capture_input:
            media_ingress.submit_interactions(
                str(pkg.get("client_id") or "websocket"),
                interactions,
                source_ts_ms=source_ts,
            )
        else:
            capture_input.submit_interactions(interactions, source_ts=source_ts)


def _trace_text_input(
    pkg: dict[str, Any], client_id: str, count: int, outcome: str,
    *, reason: str = "",
) -> None:
    """Trace wire versus conversation identity without recording user text."""
    entry = pkg.get("_session_entry")
    capture = entry.capture if entry else runtime.capture_input
    raw_sid = pkg.get("session_id")
    raw_final = pkg.get("is_final")
    payload = {
        "client_id": client_id,
        "packet_count": count,
        "session_id_present": "session_id" in pkg,
        "client_session_id": raw_sid[:256] if isinstance(raw_sid, str) else None,
        "client_session_id_type": type(raw_sid).__name__,
        "resolved_session_id": entry.session_id if entry else "",
        "capture_source_id": str(getattr(capture, "source_id", "") or ""),
        "is_final": raw_final if isinstance(raw_final, bool) else None,
        "is_final_type": type(raw_final).__name__,
        "text_length": len(str(pkg.get("text") or "")),
        "outcome": outcome,
        "reason": reason,
    }
    _emit_event_safely("ws_text_input", payload)
    print(f"[{_now_str()}] ws_text_input " + json.dumps(payload, ensure_ascii=True), flush=True)


async def _handle_asr_result(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
) -> None:
    """Forward one client-side streaming ASR final into the perception plane.

    Every ``submit_text`` becomes a complete speech_final brain input, so
    only ``is_final`` results may be forwarded — one decision turn would
    start per interim hypothesis otherwise. Send-only clients (phone ASR)
    need no media session; session_id selects the conversation independently
    of the transport's server-side client_id.
    """
    entry = pkg.get("_session_entry")
    capture_input = entry.capture if entry else runtime.capture_input
    submit_text = getattr(capture_input, "submit_text", None)
    if not callable(submit_text):
        _trace_text_input(pkg, client_id, count, "ignored", reason="capture_unavailable")
        return
    if pkg.get("is_final") is not True:
        _trace_text_input(pkg, client_id, count, "ignored", reason="not_final")
        return
    text = str(pkg.get("text") or "").strip()
    if not bindings.admits_input(client_id, "text", session_id=entry.session_id if entry else "default"):
        _trace_text_input(pkg, client_id, count, "ignored", reason="unbound_input")
        return
    if not text:
        _trace_text_input(pkg, client_id, count, "ignored", reason="empty_text")
        return
    source_ts = int(pkg.get("source_ts") or pkg.get("timestamp") or 0)
    role_text = getattr(capture_input, "submit_role_text", None)
    if callable(role_text):
        role_text(text, source_ts=source_ts or None,
                  source=bindings.input_source(client_id, "text", session_id=entry.session_id if entry else "default"))
    else:
        submit_text(text, source_ts=source_ts or None)
    _trace_text_input(pkg, client_id, count, "submitted")


async def _handle_media_packet(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
    received_ns: int | None = None,
) -> None:
    # media_received_ns must reflect wire arrival, not handler dispatch:
    # with serial dispatch a dispatch-time stamp silently absorbs every
    # earlier handler's execution time into the uplink latency metric.
    if received_ns is None:
        received_ns = time.time_ns()
    entry = pkg.get("_session_entry")
    capture_input = entry.capture if entry else runtime.capture_input
    if capture_input is None:
        return
    source_ts = int(pkg.get("source_ts") or time.time() * 1000)
    image_bytes, audio_bytes, audio_sample_rate = decode_media_payloads(pkg)
    if image_bytes:
        _record_media_receive(
            client_id,
            kind="video",
            source_ts_ms=int(pkg.get("image_source_ts") or source_ts),
            received_ns=received_ns,
            transport="websocket",
        )
    if audio_bytes:
        _record_media_receive(
            client_id,
            kind="audio",
            source_ts_ms=int(pkg.get("audio_source_ts") or source_ts),
            received_ns=received_ns,
            transport="websocket",
        )
    if image_bytes and not session_service.accepts(client_id, "video", "websocket"):
        image_bytes = b""
    if audio_bytes and not session_service.accepts(client_id, "audio", "websocket"):
        audio_bytes = b""
    default_conversation = entry is None or entry.session_id == "default"
    if default_conversation and (image_bytes or audio_bytes):
        runtime.media_client_ids.add(client_id)
    if count == 1 or audio_bytes:
        _emit_media_packet_event(pkg, client_id, source_ts, image_bytes, audio_bytes)
    if default_conversation:
        _apply_media_settings(pkg)
    raw_interactions = pkg.get("interactions")
    interactions = raw_interactions if isinstance(raw_interactions, list) else []
    if not device_registry.is_device(client_id):
        interactions = _filter_browser_motion_interactions(interactions)
    pkg = {
        **pkg,
        "client_id": client_id,
        "audio_sample_rate": audio_sample_rate,
    }
    await _feed_media_packet(
        capture_input,
        pkg,
        source_ts,
        image_bytes,
        audio_bytes,
        interactions,
    )
    adapter_audio_count = 0
    if device_registry.is_device(client_id) and audio_bytes:
        snapshot_fn = getattr(runtime.capture_input, "snapshot", None)
        snapshot = snapshot_fn() if callable(snapshot_fn) else {}
        adapter_audio_count = int(snapshot.get("audio_chunks_received") or 0)
    if (
        count == 1
        or count % 50 == 0
        or adapter_audio_count == 1
        or (adapter_audio_count > 0 and adapter_audio_count % 50 == 0)
    ):
        audio_level = pkg.get("audio_level")
        level_text = f" level={audio_level}" if audio_level is not None else ""
        print(
            f"[{_now_str()}] media #{count}: "
            f"image={len(image_bytes)}B audio={len(audio_bytes)}B "
            f"interactions={len(interactions)}{level_text}",
            flush=True,
        )




async def _handle_device_sensor(pkg, client_id, count):
    await device_registry.send_context({**pkg, "type": "sensor"}, exclude_client=client_id)
    capture = runtime.capture_input
    if capture is not None and isinstance(pkg.get("payload"), dict):
        capture.submit_body_state({"sensors": {str(pkg.get("stream") or "sensor"): pkg["payload"]}},
                                  source_ts=pkg.get("source_ts"), device_id=client_id + ":sensor")


async def _handle_session(pkg: dict[str, Any], client_id: str, count: int) -> None:
    del count
    ws = _client_socket(client_id)
    if ws is None:
        return
    try:
        sid = resolve_session_id(pkg)
        if device_registry.is_device(client_id) and sid != "default":
            raise SessionError("device_session_only_default", "Device media connections use the default conversation")
        if pkg["type"] == "session_open":
            monitor = pkg.get("monitor_enabled")
            if "monitor_enabled" in pkg and not isinstance(monitor, bool):
                raise SessionError("invalid_monitor_enabled", "monitor_enabled must be a boolean")
            use_tts = pkg.get("use_tts")
            if "use_tts" in pkg and not isinstance(use_tts, bool):
                raise SessionError("invalid_use_tts", "use_tts must be a boolean")
            asr_enabled = pkg.get("asr_enabled")
            if "asr_enabled" in pkg and not isinstance(asr_enabled, bool):
                raise SessionError("invalid_asr_enabled", "asr_enabled must be a boolean")
            proactive_enabled = pkg.get("proactive_enabled")
            if "proactive_enabled" in pkg and not isinstance(proactive_enabled, bool):
                raise SessionError("invalid_proactive_enabled", "proactive_enabled must be a boolean")
            clear_on_disconnect = pkg.get("clear_on_disconnect")
            if "clear_on_disconnect" in pkg and not isinstance(clear_on_disconnect, bool):
                raise SessionError("invalid_clear_on_disconnect", "clear_on_disconnect must be a boolean")
            if not runtime.running:
                raise SessionError("agent_not_ready", "Start the backend agent before opening a conversation")
            if device_registry.catalog_digest() != getattr(agent_lifecycle, "_declaration_digest", None):
                raise SessionError("agent_not_ready", "Backend is applying a device declaration")
            if monitor is True:
                from utils.telemetry import start_monitor
                start_monitor(enabled=True)
            entry = await conversation_sessions.open(sid, client_id, monitor=monitor, use_tts=use_tts,
                                                     asr_enabled=asr_enabled, proactive_enabled=proactive_enabled,
                                                     clear_on_disconnect=clear_on_disconnect)
            if sid == "default":
                await media_ingress.start()
            state = entry.state
        elif pkg["type"] == "session_barrier":
            timeout_sec = pkg.get("timeout_sec", 60)
            if (isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float))
                    or not 0 < timeout_sec <= 120):
                raise SessionError("invalid_barrier_timeout", "timeout_sec must be between 0 and 120 seconds")
            state = await conversation_sessions.barrier(sid, client_id, timeout_sec=timeout_sec)
        else:
            if sid == "default":
                await media_ingress.stop()
            state = await conversation_sessions.close(sid, clear=pkg["type"] == "session_clear")
            output_router.clear_session(sid)
            await _broadcast({"type": "stop_audio", "session_id": sid, "payload": {"reason": pkg["type"]}})
        output_router.enqueue(ws, {**session_result(pkg, state=state),
                                  **({"monitor_enabled": entry.monitor_enabled,
                                      "use_tts": entry.session.snapshot()["settings"]["use_tts"],
                                      "asr_enabled": entry.session.snapshot()["settings"]["asr_enabled"],
                                      "proactive_enabled": entry.session.snapshot()["settings"]["proactive_enabled"],
                                      "clear_on_disconnect": entry.clear_on_disconnect}
                                     if pkg["type"] == "session_open" else {})})
    except SessionError as exc:
        output_router.enqueue(ws, session_result(pkg, error=exc))
    except Exception as exc:
        output_router.enqueue(ws, session_result(pkg, error=SessionError("session_operation_failed", str(exc))))


async def _handle_browser_playback(pkg: dict[str, Any], client_id: str, count: int) -> None:
    del count
    ws = _client_socket(client_id)
    if ws is None or not isinstance(pkg.get("enabled"), bool):
        return
    declaration = device_registry.declaration_for_client(client_id)
    if device_registry.is_device(client_id) and (declaration is None or declaration.device_type != "browser"):
        return
    output_router.set_browser_playback(ws, pkg["enabled"])


# Dispatch groups.  Media packets remain the default branch for protocol
# compatibility; management, diagnostics, transport negotiation, device
# control and conversation lifecycle each have their own explicit group so
# nothing accidental rides the media default.
_WS_SESSION_HANDLERS = {
    "session_open": _handle_session,
    "session_close": _handle_session,
    "session_clear": _handle_session,
    "session_barrier": _handle_session,
}
_WS_MANAGEMENT_HANDLERS = {
    "agent_lifecycle": _handle_agent_lifecycle,
    "browser_playback": _handle_browser_playback,
}
_WS_DEVICE_HANDLERS = {
    "device_hello": _handle_device_hello,
    "media_hello": _handle_device_hello,
    "agent_audio_status": _handle_agent_audio_status,
    "microphone_status": _handle_microphone_status,
    "priority_speech": _handle_priority_speech,
    "sensor": _handle_device_sensor,
    "wonderbot_sensor": _handle_device_sensor,
}
_WS_TRANSPORT_HANDLERS = {
    "webrtc_offer": _handle_webrtc_offer,
    "webrtc_ice_candidate": _handle_webrtc_ice_candidate,
    "webrtc_close": _handle_webrtc_close,
}
_WS_DIAGNOSTIC_HANDLERS = {
    "clock_probe": _handle_clock_probe,
    "latency_probe": _handle_latency_probe,
}
# Text input from send-only clients (phone ASR); media packets remain the
# default branch below.
_WS_CONTENT_HANDLERS = {
    "asr_result": _handle_asr_result,
}
_WS_MESSAGE_HANDLERS = {
    **_WS_SESSION_HANDLERS,
    **_WS_MANAGEMENT_HANDLERS,
    **_WS_DEVICE_HANDLERS,
    **_WS_TRANSPORT_HANDLERS,
    **_WS_DIAGNOSTIC_HANDLERS,
    **_WS_CONTENT_HANDLERS,
}


async def _handle_ws_package(
    pkg: dict[str, Any],
    client_id: str,
    count: int,
    received_ns: int | None = None,
) -> None:
    if websocket_connections.is_retired(client_id):
        return
    handler = _WS_MESSAGE_HANDLERS.get(pkg.get("type"), _handle_media_packet)
    if handler is _handle_asr_result:
        _trace_text_input(pkg, client_id, count, "received")
    if handler in {_handle_media_packet, _handle_asr_result, _handle_microphone_status,
                   _handle_agent_audio_status, _handle_priority_speech} and runtime.observer is not None:
        try:
            sid = resolve_session_id(pkg)
            entry = await conversation_sessions.resolve(
                sid, client_id, force_default=device_registry.is_device(client_id),
            )
        except SessionError as exc:
            if handler is _handle_asr_result:
                _trace_text_input(pkg, client_id, count, "rejected", reason=exc.code)
            ws = _client_socket(client_id)
            if ws is not None:
                output_router.enqueue(ws, {"type": "session_error", "session_id": pkg.get("session_id", "default"),
                                           "error": exc.code, "message": str(exc)})
            return
        pkg = {**pkg, "_session_entry": entry}
    if handler is _handle_media_packet:
        # Only the media handler records wire markers; forward the reader's
        # arrival stamp so slow handlers can no longer masquerade as uplink.
        await handler(pkg, client_id, count, received_ns)
        return
    await handler(pkg, client_id, count)


def _disconnect_ws(ws: Any, client_id: str, count: int, start_time: float) -> None:
    was_replaced = websocket_connections.is_retired(client_id)
    conversation_sessions.disconnect(client_id)
    _ingress_sessions.pop(client_id, None)
    output_router.disconnect(ws)
    websocket_connections.remove(ws)
    _media_receive_markers_by_client.pop(client_id, None)
    was_device = device_registry.is_device(client_id)
    owned_audio = bindings.admits_input(client_id, "audio", count_drop=False)
    was_media_client = client_id in runtime.media_client_ids
    # Finalize in reader order while the old owner is still registered. Once
    # detach rebinds the role, its microphone control must no longer be admitted.
    if was_media_client and not was_replaced and owned_audio:
        media_ingress.offer_finalize(client_id, "media_client_disconnected")
    else:
        runtime.media_client_ids.discard(client_id)
    if was_device:
        physical_id = device_registry.media_device_id(client_id)
        capture = runtime.capture_input
        if capture is not None and hasattr(capture, "forget_device"):
            capture.forget_device(physical_id)
            capture.forget_device(client_id + ":sensor")
        device_registry.unregister_client_id(client_id)
        print(f"[{_now_str()}] device disconnected {client_id}", flush=True)
        _report_agent_state(
            key="device_link",
            status="disconnected",
            reason="transport_disconnected",
            message="设备连接已断开，当前无法可靠执行设备动作",
            severity="warning",
            active=True,
        )
    device_registry.unregister_client_id(client_id)
    bindings.prune_sessions()
    session_service.disconnect(client_id)
    asyncio.get_running_loop().create_task(webrtc_manager.close(client_id))
    elapsed = time.time() - start_time
    rate = count / elapsed if elapsed > 0 else 0
    _emit_event_safely("ws_client_disconnect", {
        "client_id": client_id,
        "client_count": len(runtime.clients),
        "packet_count": count,
        "elapsed_sec": elapsed,
        "was_device": was_device,
        "transport": str(getattr(ws, "transport_name", "websocket")),
    })
    print(
        f"[{_now_str()}] {getattr(ws, 'transport_name', 'websocket')} disconnected "
        f"{client_id}. {count} packages in "
        f"{elapsed:.1f}s ({rate:.1f}/s)",
        flush=True,
    )


async def _serve_local_ipc_connection(connection: LocalIpcConnection) -> None:
    """Route one local connection by its first package.

    Media and device registration share the same Unix socket and transport
    framing. Their first package is ``media_hello`` or ``device_register``.
    Legacy hello names remain accepted during migration.
    """

    first = await connection.receive_package()
    if isinstance(first, dict) and first.get("type") in {"device_register", "sdk_hello"}:
        registration = (
            first.get("device")
            if first.get("type") == "device_register"
            else first.get("sdk")
        )
        registration = registration if isinstance(registration, dict) else {}
        sdk_id = str(
            registration.get("device_id") or registration.get("sdk_id") or ""
        ).strip()
        if not sdk_id:
            await connection.send_text(json.dumps({
                "protocol": "venom-device/1",
                "type": (
                    "device_registered"
                    if first.get("type") == "device_register"
                    else "sdk_welcome"
                ),
                "device_id": "",
                "sdk_id": "",
                "ok": False,
                "reason": "declaration sdk_id must be non-empty",
                "tools": [],
            }, ensure_ascii=False))
            return
        session = DeviceChannelSession(
            ws=connection,
            sdk_id=sdk_id,
            registry=device_registry,
        )
        await session.run(first_package=first)
        return

    client_id = _connect_ws(connection, transport="local_ipc")
    await _send_json(connection, _status_payload())
    count = 0
    start_time = time.time()

    def _report_ingress_drop(kind: str, total: int) -> None:
        if total == 1 or total % 16 == 0:
            _emit_event_safely("local_ipc_ingress_overflow", {
                "client_id": client_id,
                "kind": kind,
                "dropped": total,
                **ingress_queue.snapshot(),
            })

    ingress_queue = LocalIpcIngressQueue(max_media=64, on_drop=_report_ingress_drop)

    async def _read_socket() -> None:
        nonlocal count
        package = first
        while True:
            if package is not None:
                count += 1
                _record_local_ipc_wire_receive(client_id, package)
                package = _prepare_media_package(package, client_id)
                if package is not None:
                    ingress_queue.put_nowait(package)
            package = await _receive_ws_package(connection)

    async def _consume_ingress() -> None:
        while True:
            package = await ingress_queue.get()
            if package is None:
                return
            if isinstance(package, bytes):
                await _handle_binary_frame(
                    client_id,
                    package,
                    transport="local_ipc",
                )
            else:
                await _handle_ws_package(package, client_id, count)

    reader_task = asyncio.create_task(_read_socket(), name="local-ipc-read")
    consumer_task = asyncio.create_task(_consume_ingress(), name="local-ipc-ingress")
    try:
        done, pending = await asyncio.wait(
            {reader_task, consumer_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            exc = task.exception()
            if exc is not None:
                raise exc
    finally:
        ingress_queue.close()
        await asyncio.gather(reader_task, consumer_task, return_exceptions=True)
        _disconnect_ws(connection, client_id, count, start_time)


# Reader/consumer split for /ws: the reader stamps wire arrival and offers
# packages without waiting for a handler.  Media capacity is bounded and
# latest-real-time biased; controls remain lossless and ordered.
_WS_PACKAGE_QUEUE_LIMIT = 256
_WS_SLOW_HANDLER_LOG_MS = 50.0


@app.websocket("/ws")
async def ws_handler(ws: WebSocket) -> None:
    await ws.accept()
    client_id = _connect_ws(ws)
    await _send_json(ws, _status_payload())
    count = 0
    start_time = time.time()

    def _report_ingress_drop(kind: str, total: int) -> None:
        if total == 1 or total % 16 == 0:
            _emit_event_safely("ws_ingress_overflow", {
                "client_id": client_id,
                "kind": kind,
                "dropped": total,
                **package_queue.snapshot(),
            })

    package_queue = WebSocketIngressQueue(
        max_media=_WS_PACKAGE_QUEUE_LIMIT,
        on_drop=_report_ingress_drop,
    )

    async def _read_socket() -> None:
        nonlocal count
        while True:
            pkg = await _receive_ws_package(ws)
            if pkg is None:
                continue
            count += 1
            pkg = _prepare_media_package(pkg, client_id)
            if pkg is not None:
                package_queue.offer(count, pkg, time.time_ns())

    async def _consume_packages() -> None:
        while True:
            package_count, pkg, arrival_ns = await package_queue.get()
            handler_started = time.perf_counter()
            try:
                if isinstance(pkg, bytes):
                    await _handle_binary_frame(
                        client_id,
                        pkg,
                        received_ns=arrival_ns,
                    )
                else:
                    await _handle_ws_package(
                        pkg,
                        client_id,
                        package_count,
                        received_ns=arrival_ns,
                    )
            finally:
                elapsed_ms = (time.perf_counter() - handler_started) * 1000.0
                if isinstance(pkg, bytes) and pkg[:1] == b"\x01":
                    # Use the active observer explicitly: a long-lived socket
                    # task can retain an observer from a cleared session.
                    emit_event("water_ui", "video_ingress", {
                        "client_id": client_id,
                        "source_ts": int.from_bytes(pkg[1:9], "big") if len(pkg) >= 9 else 0,
                        "received_timestamp_ms": arrival_ns // 1_000_000,
                        "dispatch_delay_ms": round(max(0.0,
                            (time.time_ns() - arrival_ns) / 1_000_000 - elapsed_ms), 2),
                        "handler_ms": round(elapsed_ms, 2),
                        "image_bytes": max(0, len(pkg) - 9),
                        **package_queue.snapshot(),
                    }, observer=runtime.observer)
                if elapsed_ms >= _WS_SLOW_HANDLER_LOG_MS:
                    if isinstance(pkg, bytes):
                        package_type = "binary_frame"
                    elif isinstance(pkg, dict):
                        package_type = str(pkg.get("type") or "unknown")[:32]
                    else:
                        package_type = type(pkg).__name__
                    print(
                        f"[{_now_str()}] slow ws handler type={package_type} "
                        f"count={package_count} duration_ms={elapsed_ms:.1f} "
                        f"backlog={package_queue.qsize()} client={client_id}",
                        flush=True,
                    )

    reader_task = asyncio.create_task(_read_socket(), name="ws-read")
    consumer_task = asyncio.create_task(_consume_packages(), name="ws-consume")
    try:
        done, pending = await asyncio.wait(
            {reader_task, consumer_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            exc = task.exception()
            if exc is not None:
                raise exc
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        error_type = type(exc).__name__
        error_text = str(exc)[:500]
        _emit_event_safely("ws_package_error", {
            "client_id": client_id,
            "packet_count": count,
            "error_type": error_type,
            "error": error_text,
        })
        print(
            f"[{_now_str()}] ERROR: websocket package handling failed "
            f"client={client_id} packet={count}: {error_type}: {error_text}\n"
            f"{traceback.format_exc()}",
            flush=True,
        )
        try:
            await _send_json(ws, {
                "type": "server_error",
                "error_type": error_type,
                "message": error_text,
                "packet_count": count,
            })
            await ws.close(code=1011, reason="Venom package handling failed")
        except Exception:
            pass
    finally:
        for task in (reader_task, consumer_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(reader_task, consumer_task, return_exceptions=True)
        _disconnect_ws(ws, client_id, count, start_time)


@app.websocket("/ws/sdk/{sdk_id}")
async def sdk_channel_ws(ws: WebSocket, sdk_id: str) -> None:
    """Legacy alias for the V1 device registration/tool channel."""
    await ws.accept()
    session = DeviceChannelSession(ws=ws, sdk_id=sdk_id, registry=device_registry)
    try:
        await session.run()
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/device/{device_id}")
async def device_protocol_ws(ws: WebSocket, device_id: str) -> None:
    """V1 device declaration, updates and tool-call routing."""

    await ws.accept()
    session = DeviceChannelSession(
        ws=ws,
        device_id=device_id,
        registry=device_registry,
    )
    try:
        await session.run()
    except WebSocketDisconnect:
        pass


app.include_router(create_system_router(
    frontend_dir=_FRONTEND_DIR,
    status_payload=_status_payload,
    start_agent=start_agent,
    stop_agent=stop_agent,
    update_config=update_config,
))
app.include_router(create_media_router(
    runtime,
    effective_video_source=_effective_video_source,
))
app.include_router(create_logs_router(_ROOT))
app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="static")


def main() -> None:
    cert_path, key_path = _ensure_cert()
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        server_socket.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_EXCLUSIVEADDRUSE,
            1,
        )
    else:
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        # Reserve the port before printing URLs. VS Code can automatically
        # detect terminal URLs and otherwise race the backend by forwarding
        # localhost:PORT before Uvicorn binds it.
        server_socket.bind((HOST, PORT))
        server_socket.listen(2048)
        server_socket.setblocking(False)
    except Exception:
        server_socket.close()
        raise

    local_ip = _get_local_ip()
    print(f"\n{'=' * 50}")
    print("  Venom backend (HTTPS)")
    print(f"  HOST: {HOST}  PORT: {PORT}")
    print(f"  本机访问: https://localhost:{PORT}")
    if local_ip != "127.0.0.1":
        print(f"  局域网访问: https://{local_ip}:{PORT}")
        print(f"  WSS:        wss://{local_ip}:{PORT}/ws")
    else:
        print(f"  WSS:        wss://localhost:{PORT}/ws")
    print("  [自签名证书] 浏览器会提示不安全，点击'高级 → 继续访问'即可")
    print(f"{'=' * 50}\n")

    try:
        config = uvicorn.Config(
            app,
            host=HOST,
            port=PORT,
            ssl_certfile=str(cert_path),
            ssl_keyfile=str(key_path),
            log_level="info",
            timeout_graceful_shutdown=2,
            # uvicorn 默认 20s/20s：死连接要 ~40s 才被清掉，device 槽位释放慢。
            ws_ping_interval=10.0,
            ws_ping_timeout=10.0,
            # Keep uvicorn on the current loop policy. WonderBot BLE runs on its
            # own MTA worker thread so WinRT callbacks do not depend on this.
        )
        uvicorn.Server(config).run(sockets=[server_socket])
    except KeyboardInterrupt:
        print("[server] interrupted; shutdown complete", flush=True)
    finally:
        server_socket.close()


if __name__ == "__main__":
    main()
