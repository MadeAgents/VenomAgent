# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Unified device registry: declarations, connections and role claims.

One physical device (``device_id``) may hold several live connections: a
control channel (``/ws/device/{id}`` or legacy ``/ws/sdk/{id}``, local IPC)
and media channels (``/ws`` ``media_hello``, WebRTC).  The registry owns the
complete declaration per device, derives media role claims, and exposes the
deterministic queries that the session binding table and the tool catalog
consume.  Selection never depends on "the latest connection": explicit
configuration, declaration content and connection order decide, and every
tie-break is deterministic.

Legacy ``sdk_*`` names are accepted only at this boundary and mapped onto
``device_id``; ``profile`` remains a deployment label, never a router.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from uuid import uuid4

from config.connection_defaults import legacy_peer_capabilities, resource_family

from main_agent.contracts import ToolSpec

from backend.protocol.legacy import tool_moves_body


REBUILD_DEBOUNCE_SEC = 0.5
DEVICE_PROTOCOL = "venom-device/1"
_TOOL_KEYS = {
    "name",
    "model_schema",
    "timeout_ms",
    "concurrency_key",
    "result_behavior",
    "post_action_frame_sync",
    "resource_id",
    "affects_resource_id",
    "moves_body",
    "scopes",
}
_MEDIA_DIRECTIONS = {"device_to_venom", "venom_to_device"}
_MEDIA_KINDS = {"audio", "video", "image", "text", "data"}

# media_hello caps flags per media role.  A caps value of ``False`` opts the
# peer out of the role; missing flags keep the legacy deployment default.
_CAPS_FLAGS = {
    "perception.image": "input_image",
    "perception.audio": "input_audio",
    "output.audio": "output_audio",
}


class DeviceChannelError(RuntimeError):
    """A tunneled device channel call cannot be completed."""


# ---------------------------------------------------------------------------
# Declaration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CapabilityManual:
    id: str
    format: str
    content: str


@dataclass(frozen=True)
class MediaStreamSpec:
    id: str
    direction: str
    kind: str
    encoding: str
    sample_rate: int = 0
    channels: int = 0


@dataclass(frozen=True)
class DeviceDeclaration:
    """Parsed device snapshot: tools, manuals, identity and media streams."""

    device_id: str
    version: str
    perception_map: dict[str, str]
    control_map: dict[str, str]
    output_map: dict[str, str]
    tools: tuple[ToolSpec, ...]
    manuals: tuple[CapabilityManual, ...]
    media_streams: tuple[MediaStreamSpec, ...]
    capability_prompt: str
    device_prompt: str
    digest: str
    profile: str = ""
    device_type: str = ""

    @property
    def sdk_id(self) -> str:
        """Legacy wire alias; registry keys always use device_id."""
        return self.device_id

    @classmethod
    def parse(
        cls,
        payload: Any,
        *,
        expected_sdk_id: str | None = None,
    ) -> "DeviceDeclaration":
        if not isinstance(payload, dict):
            raise ValueError("sdk_hello payload must be an object")
        sdk_id = str(payload.get("device_id") or payload.get("sdk_id") or "").strip()
        if not sdk_id:
            raise ValueError("declaration sdk_id must be non-empty")
        if expected_sdk_id is not None and sdk_id != expected_sdk_id:
            raise ValueError(
                f"declaration sdk_id {sdk_id!r} does not match path sdk_id {expected_sdk_id!r}"
            )

        manifest = payload.get("manifest")
        if not isinstance(manifest, dict):
            raise ValueError("declaration manifest must be an object")
        perception_map = _parse_capability_map(
            manifest.get("perception"),
            prefix="perception.",
            field="manifest.perception",
        )
        control = manifest.get("control")
        if control is None:
            control = {}
        if not isinstance(control, dict):
            raise ValueError("declaration manifest.control must be an object")
        for capability, tool in control.items():
            if not str(capability).startswith("control."):
                raise ValueError(
                    f"manifest control capability names must use control.* (got {capability!r})"
                )
            if not str(tool or "").strip():
                raise ValueError("manifest control tool names must be non-empty")
        control_map = {str(k): str(v) for k, v in control.items()}
        if len(set(control_map.values())) != len(control_map):
            raise ValueError("manifest control tool names must be unique")
        output_map = _parse_capability_map(
            manifest.get("output"),
            prefix="output.",
            field="manifest.output",
        )

        raw_tools = payload.get("tools")
        if raw_tools is None:
            raw_tools = []
        if not isinstance(raw_tools, list):
            raise ValueError("declaration tools must be a list")
        tools: list[ToolSpec] = []
        for item in raw_tools:
            if not isinstance(item, dict):
                raise ValueError("each declared tool must be an object")
            schema = item.get("model_schema")
            if not isinstance(schema, dict):
                raise ValueError("declared tool model_schema must be an object")
            tool_name = str(item.get("name") or "")
            raw_scopes = item.get("scopes", ["task"])
            if not isinstance(raw_scopes, list):
                raise ValueError("declared tool scopes must be a list")
            try:
                spec = ToolSpec(
                    name=tool_name,
                    model_schema=schema,
                    timeout_ms=int(item.get("timeout_ms") or 30_000),
                    concurrency_key=str(item.get("concurrency_key") or ""),
                    result_behavior=str(item.get("result_behavior") or "observe"),
                    post_action_frame_sync=bool(item.get("post_action_frame_sync", False)),
                    resource_id=str(item.get("resource_id") or ""),
                    affects_resource_id=str(item.get("affects_resource_id") or ""),
                    moves_body=tool_moves_body(item),
                    scopes=frozenset(raw_scopes),
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f"invalid ToolSpec: {exc}") from exc
            tools.append(spec)
        names = [spec.name for spec in tools]
        if len(names) != len(set(names)):
            raise ValueError("declared tool names must be unique")
        manuals = _parse_manuals(payload.get("manuals"))
        media_streams = _parse_media_streams(payload.get("media"))
        prompts = payload.get("prompts")
        prompts = prompts if isinstance(prompts, dict) else {}
        identity = payload.get("identity")
        identity = identity if isinstance(identity, dict) else {}
        legacy_manual = str(prompts.get("capability") or "").strip()
        if not manuals and legacy_manual:
            manuals = (
                CapabilityManual(id="legacy.capabilities", format="markdown", content=legacy_manual),
            )
        capability_prompt = "\n\n".join(
            manual.content.strip() for manual in manuals if manual.content.strip()
        )
        device_prompt = str(identity.get("prompt") or prompts.get("device") or "")

        normalized = {
            "device_id": sdk_id,
            "profile": str(payload.get("profile") or payload.get("sdk_id") or sdk_id),
            "device_type": str(payload.get("device_type") or "legacy"),
            "version": str(payload.get("version") or "1"),
            "manifest": {
                "perception": perception_map,
                "control": control_map,
                "output": output_map,
            },
            "tools": [
                {
                    "name": spec.name,
                    "model_schema": spec.model_schema,
                    "timeout_ms": spec.timeout_ms,
                    "concurrency_key": spec.concurrency_key,
                    "result_behavior": spec.result_behavior,
                    "post_action_frame_sync": spec.post_action_frame_sync,
                    "resource_id": spec.resource_id,
                    "affects_resource_id": spec.affects_resource_id,
                    "moves_body": spec.moves_body,
                    "scopes": sorted(spec.scopes),
                }
                for spec in tools
            ],
            "manuals": [manual.__dict__ for manual in manuals],
            "identity": {"prompt": device_prompt},
            "media": {"streams": [stream.__dict__ for stream in media_streams]},
        }
        digest = hashlib.sha256(
            json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return cls(
            device_id=sdk_id,
            profile=str(payload.get("profile") or payload.get("sdk_id") or sdk_id),
            device_type=str(payload.get("device_type") or "legacy"),
            version=normalized["version"],
            perception_map=perception_map,
            control_map=control_map,
            output_map=output_map,
            tools=tuple(tools),
            manuals=manuals,
            media_streams=media_streams,
            capability_prompt=capability_prompt,
            device_prompt=device_prompt,
            digest=digest,
        )

    def media_stream(
        self,
        *,
        kind: str,
        direction: str,
    ) -> MediaStreamSpec | None:
        return next(
            (
                stream
                for stream in self.media_streams
                if stream.kind == kind and stream.direction == direction
            ),
            None,
        )


def _parse_capability_map(
    payload: Any,
    *,
    prefix: str,
    field: str,
) -> dict[str, str]:
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"declaration {field} must be an object")
    parsed = {str(key): str(value or "").strip() for key, value in payload.items()}
    for capability, provider in parsed.items():
        if not capability.startswith(prefix):
            raise ValueError(f"{field} capability names must use {prefix}*")
        if not provider:
            raise ValueError(f"{field} providers must be non-empty")
    return parsed


def _parse_manuals(payload: Any) -> tuple[CapabilityManual, ...]:
    if payload is None:
        return ()
    if not isinstance(payload, list):
        raise ValueError("declaration manuals must be a list")
    manuals: list[CapabilityManual] = []
    ids: set[str] = set()
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("each capability manual must be an object")
        manual_id = str(item.get("id") or "").strip()
        content = str(item.get("content") or "").strip()
        format_name = str(item.get("format") or "markdown").strip().lower()
        if not manual_id or manual_id in ids:
            raise ValueError("capability manual ids must be non-empty and unique")
        if format_name != "markdown":
            raise ValueError("capability manual format must be markdown")
        ids.add(manual_id)
        manuals.append(CapabilityManual(manual_id, format_name, content))
    return tuple(manuals)


def _parse_media_streams(payload: Any) -> tuple[MediaStreamSpec, ...]:
    if payload is None:
        return ()
    if not isinstance(payload, dict):
        raise ValueError("declaration media must be an object")
    raw_streams = payload.get("streams") or []
    if not isinstance(raw_streams, list):
        raise ValueError("declaration media.streams must be a list")
    streams: list[MediaStreamSpec] = []
    ids: set[str] = set()
    for item in raw_streams:
        if not isinstance(item, dict):
            raise ValueError("each media stream must be an object")
        stream_id = str(item.get("id") or "").strip()
        direction = str(item.get("direction") or "").strip()
        kind = str(item.get("kind") or "").strip()
        encoding = str(item.get("encoding") or "").strip()
        if not stream_id or stream_id in ids:
            raise ValueError("media stream ids must be non-empty and unique")
        if direction not in _MEDIA_DIRECTIONS:
            raise ValueError(f"invalid media stream direction: {direction!r}")
        if kind not in _MEDIA_KINDS:
            raise ValueError(f"invalid media stream kind: {kind!r}")
        if not encoding:
            raise ValueError("media stream encoding must be non-empty")
        sample_rate = int(item.get("sample_rate") or 0)
        channels = int(item.get("channels") or 0)
        if sample_rate < 0 or channels < 0:
            raise ValueError("media sample_rate/channels cannot be negative")
        ids.add(stream_id)
        streams.append(
            MediaStreamSpec(
                id=stream_id,
                direction=direction,
                kind=kind,
                encoding=encoding,
                sample_rate=sample_rate,
                channels=channels,
            )
        )
    return tuple(streams)


# ---------------------------------------------------------------------------
# Session (one connected adapter channel)
# ---------------------------------------------------------------------------
class DeviceChannelSession:
    """Routes protocol ``tool_call`` requests to the adapter and results back."""

    def __init__(
        self,
        *,
        ws: Any,
        registry: "DeviceRegistry",
        device_id: str = "",
        sdk_id: str = "",
    ) -> None:
        self._ws = ws
        self._device_id = str(device_id or sdk_id)
        self.connection_id = uuid4().hex
        self._registry = registry
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._call_sessions: dict[str, str] = {}
        self._declaration: DeviceDeclaration | None = None
        self._welcomed = False
        # Shared busy keys for ChannelToolHandler concurrency gating.
        self.busy_keys: set[str] = set()

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def sdk_id(self) -> str:
        return self.device_id

    @property
    def declaration(self) -> DeviceDeclaration | None:
        return self._declaration

    async def run(
        self,
        *,
        expected_identity: str | None = None,
        first_package: dict[str, Any] | None = None,
    ) -> None:
        """Handshake (device_register -> device_registered) and serve updates/results."""
        from fastapi import WebSocketDisconnect  # local: avoids import at module load

        try:
            if first_package is None:
                raw = await self._ws.receive_text()
                try:
                    pkg = json.loads(raw)
                except json.JSONDecodeError:
                    pkg = None
            else:
                pkg = first_package
            declaration = None
            reason = ""
            message_type = str(pkg.get("type") or "") if isinstance(pkg, dict) else ""
            if not isinstance(pkg, dict) or message_type not in {
                "device_register",
                "sdk_hello",
            }:
                reason = "first message must be device_register"
            else:
                try:
                    declaration = DeviceDeclaration.parse(
                        pkg.get("device") if message_type == "device_register" else pkg.get("sdk"),
                        expected_sdk_id=self._device_id,
                    )
                except ValueError as exc:
                    reason = str(exc)
            if declaration is not None and expected_identity is not None:
                if declaration.profile != expected_identity and declaration.device_id != expected_identity:
                    reason = "device does not match the requested profile"
                    declaration = None
            if declaration is None:
                await self._send({
                    "protocol": DEVICE_PROTOCOL,
                    "type": (
                        "device_registered"
                        if message_type == "device_register"
                        else "sdk_welcome"
                    ),
                    "device_id": self._device_id,
                    "sdk_id": self._device_id,
                    "ok": False,
                    "reason": reason,
                    "tools": [],
                })
                print(f"[device-registry] hello rejected device_id={self._device_id}: {reason}", flush=True)
                return

            self._declaration = declaration
            previous = self._registry.attach(self)
            if previous is not None:
                await previous.close_replaced()
            self._registry.store_declaration(declaration)
            self._welcomed = True
            await self._send({
                "protocol": DEVICE_PROTOCOL,
                "type": (
                    "device_registered"
                    if message_type == "device_register"
                    else "sdk_welcome"
                ),
                "device_id": declaration.device_id,
                "sdk_id": declaration.device_id,
                "ok": True,
                "reason": "",
                "tools": [spec.name for spec in declaration.tools],
                "digest": declaration.digest[:12],
            })
            print(
                f"[device-registry] declared device_id={declaration.device_id} "
                f"tools={[s.name for s in declaration.tools]} digest={declaration.digest[:8]}",
                flush=True,
            )

            while True:
                raw = await self._ws.receive_text()
                try:
                    pkg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(pkg, dict):
                    continue
                msg_type = str(pkg.get("type") or "")
                if msg_type in {"tool_result", "sdk_call_result"}:
                    call_id = str(pkg.get("call_id") or "")
                    if not self._resolve(call_id, pkg):
                        print(
                            f"[device-registry] STALE tool_result call_id={call_id} "
                            f"device_id={self._device_id}: no pending call (already timed "
                            "out, duplicate echo, or unknown call_id)",
                            flush=True,
                        )
                elif msg_type == "device_update":
                    await self._handle_update(pkg)
                # Unknown/other message types are ignored; tool_cancel
                # acknowledgements may appear after timeouts.
        except WebSocketDisconnect:
            pass
        finally:
            if self._welcomed:
                self._registry.detach(self)
            failed = self.fail_pending("device channel disconnected")
            if failed:
                print(
                    f"[device-registry] disconnected device_id={self._device_id} "
                    f"failed_pending={failed}",
                    flush=True,
                )

    async def call(
        self,
        *,
        call_id: str,
        tool: str,
        arguments: dict[str, Any],
        timeout_sec: float,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """Send one ``tool_call`` and await its ``tool_result``."""
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[call_id] = future
        self._call_sessions[call_id] = session_id
        if len(self._call_sessions) > 1024:
            self._call_sessions.pop(next(iter(self._call_sessions)))
        try:
            await self._send({
                "protocol": DEVICE_PROTOCOL,
                "type": "tool_call",
                "session_id": session_id,
                "call_id": call_id,
                "tool": tool,
                "arguments": arguments,
                "timeout_ms": int(max(1.0, timeout_sec) * 1000),
            })
            return await asyncio.wait_for(future, timeout=max(1.0, timeout_sec))
        finally:
            self._pending.pop(call_id, None)

    async def call_with_session(self, *, session_id: str, **kwargs) -> dict[str, Any]:
        return await self.call(session_id=session_id, **kwargs)

    async def cancel(self, call_id: str, reason: str) -> None:
        """Best-effort ``tool_cancel`` after a timeout."""
        try:
            await self._send({
                "protocol": DEVICE_PROTOCOL,
                "type": "tool_cancel",
                "session_id": getattr(self, "_call_sessions", {}).pop(call_id, "default"),
                "call_id": call_id,
                "reason": reason,
            })
        except Exception:
            pass

    async def _handle_update(self, pkg: dict[str, Any]) -> None:
        """Atomically replace tools/manuals/media for the live device session."""

        try:
            declaration = DeviceDeclaration.parse(
                pkg.get("device"), expected_sdk_id=self._device_id
            )
        except ValueError as exc:
            await self._send({
                "protocol": DEVICE_PROTOCOL,
                "type": "device_updated",
                "device_id": self._device_id,
                "ok": False,
                "reason": str(exc),
                "tools": [],
            })
            return
        self._declaration = declaration
        changed = self._registry.store_declaration(declaration)
        await self._send({
            "protocol": DEVICE_PROTOCOL,
            "type": "device_updated",
            "device_id": declaration.device_id,
            "ok": True,
            "changed": changed,
            "tools": [spec.name for spec in declaration.tools],
            "digest": declaration.digest[:12],
        })

    async def close_replaced(self) -> None:
        """Close a stale channel after a newer adapter registered this device."""

        self.fail_pending("replaced by a newer adapter device connection")
        try:
            await self._ws.close(
                code=4009,
                reason=f"Device {self._device_id} registered through a newer adapter",
            )
        except Exception:
            pass

    def _resolve(self, call_id: str, pkg: dict[str, Any]) -> bool:
        future = self._pending.pop(str(call_id or ""), None)
        getattr(self, "_call_sessions", {}).pop(str(call_id or ""), None)
        if future is None or future.done():
            return False
        result = pkg.get("result") if isinstance(pkg.get("result"), dict) else {}
        future.set_result({
            "device_confirmed": True,
            "ok": bool(pkg.get("ok", True)),
            "error": str(pkg.get("error") or ""),
            "result": result,
        })
        return True

    def fail_pending(self, reason: str) -> int:
        pending = list(self._pending.items())
        self._pending.clear()
        self._call_sessions.clear()
        for _call_id, future in pending:
            if not future.done():
                future.set_exception(DeviceChannelError(reason))
        return len(pending)

    async def _send(self, payload: dict[str, Any]) -> None:
        await self._ws.send_text(json.dumps(payload, ensure_ascii=False))


# ---------------------------------------------------------------------------
# Media connections and device records
# ---------------------------------------------------------------------------
@dataclass
class MediaConnection:
    client_id: str
    ws: Any
    device_id: str
    connection_id: str
    connected_at_ms: int
    caps: dict[str, Any]
    transport: str
    legacy_control_id: str = ""
    protocol: str = "legacy"
    implicit: bool = False
    sessions: set[str] = field(default_factory=lambda: {"default"})

    def snapshot(self) -> dict[str, Any]:
        return {"client_id": self.client_id, "device_id": self.device_id,
                "connection_id": self.connection_id, "connected_at_ms": self.connected_at_ms,
                "caps": self.caps, "transport": self.transport,
                "sdk_id": self.legacy_control_id, "protocol": self.protocol,
                "session_id": "default", "sessions": sorted(self.sessions), "implicit": self.implicit}


@dataclass(frozen=True)
class DeviceResource:
    role: str
    resource_id: str
    family: str


@dataclass
class DeviceRecord:
    device_id: str
    media: dict[str, MediaConnection] = field(default_factory=dict)
    control: DeviceChannelSession | None = None
    declaration: DeviceDeclaration | None = None
    media_declaration: DeviceDeclaration | None = None
    resources: dict[str, DeviceResource] = field(default_factory=dict)
    connected_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    last_seen_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    media_dropped: dict[str, int] = field(default_factory=dict)

    def moves_body(self) -> bool:
        declaration = self.declaration or self.media_declaration
        return bool(declaration and any(tool.moves_body for tool in declaration.tools))

    def claims(self) -> dict[str, str]:
        return {role: resource.family for role, resource in self.resources.items()}


class DeviceRegistry:
    """One device record owns its declaration, connections and derived resources."""

    def __init__(self, *, debounce_sec: float = REBUILD_DEBOUNCE_SEC) -> None:
        self._devices: dict[str, DeviceRecord] = {}
        self._media: dict[str, MediaConnection] = {}
        self._media_sockets: dict[Any, str] = {}
        self._retired: set[str] = set()
        self._managed_ids: set[str] = set()
        self._listeners: list[Callable[[], None]] = []
        self._catalog_provider: Callable[[], str] | None = None
        self._rebuild_handler: Callable[[str], Any] | None = None
        self._rebuild_tasks: dict[str, asyncio.Task[None]] = {}
        self._debounce_sec = debounce_sec
        self._catalog_digest = ""
        self.version = 0

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        self._listeners.remove(callback)

    def set_catalog_provider(self, provider: Callable[[], str]) -> None:
        self._catalog_provider = provider
        self._catalog_digest = self.catalog_digest()

    def set_rebuild_handler(self, handler: Callable[[str], Any]) -> None:
        self._rebuild_handler = handler
        self._catalog_digest = self.catalog_digest()

    def touch(self) -> None:
        self.version += 1
        for callback in tuple(self._listeners):
            callback()
        self._schedule_rebuild_if_catalog_changed()

    def register_browser(self, ws: Any, client_id: str, *, transport: str = "websocket") -> None:
        if client_id not in self._media and client_id not in self._retired:
            self.register_media(ws, client_id, {"device_id": f"browser:{client_id}",
                                               "transport": transport, "implicit": True})

    def register_media(self, ws: Any, client_id: str,
                       info: dict[str, Any] | None = None) -> tuple[str, tuple[Any, ...]]:
        info = info or {}
        device_id = str(info.get("device_id") or client_id)
        previous = self._media.get(client_id)
        old_id = self._media_sockets.get(ws)
        if old_id:
            self._remove_media(old_id)
        replaced = []
        for cid, connection in tuple(self._media.items()):
            if connection.device_id == device_id:
                replaced.append(connection.ws)
                self._remove_media(cid)
                self._retired.add(cid)
        record = self._devices.setdefault(device_id, DeviceRecord(device_id))
        connection = MediaConnection(
            client_id, ws, device_id, client_id, int(time.time() * 1000),
            dict(info.get("caps") or {}), str(info.get("transport") or "websocket"),
            str(info.get("sdk_id") or ""), str(info.get("protocol") or "legacy"),
            bool(info.get("implicit")),
            set(previous.sessions) if previous and previous.device_id == device_id else {"default"})
        self._media[client_id] = connection
        self._media_sockets[ws] = client_id
        record.media[client_id] = connection
        record.last_seen_ms = connection.connected_at_ms
        self._refresh_resources(record)
        self.touch()  # replacing one socket is atomic: bindings do not change
        return device_id, tuple(replaced)

    def register(self, ws: Any, client_id: str, info=None) -> str:
        return self.register_media(ws, client_id, info)[0]

    def _remove_media(self, client_id: str) -> None:
        connection = self._media.pop(client_id, None)
        if connection is not None:
            self._media_sockets.pop(connection.ws, None)
            record = self._devices[connection.device_id]
            record.media.pop(client_id, None)
            record.last_seen_ms = int(time.time() * 1000)
            if connection.implicit and not record.media and record.declaration is None:
                self._devices.pop(record.device_id, None)

    def unregister_client_id(self, client_id: str) -> None:
        if client_id in self._media:
            self._remove_media(client_id)
            self.touch()
        self._retired.discard(client_id)

    def unregister_ws(self, ws: Any) -> None:
        cid = self._media_sockets.get(ws)
        if cid:
            self.unregister_client_id(cid)

    def set_sessions(self, client_id: str, sessions: set[str]) -> None:
        connection = self._media.get(client_id)
        if connection and connection.implicit and connection.sessions != sessions:
            connection.sessions = set(sessions)
            self.touch()

    def is_media_client(self, client_id: str) -> bool:
        connection = self._media.get(client_id)
        return bool(connection and not connection.implicit)

    is_device = is_media_client

    @property
    def media_connected(self) -> bool:
        return any(not connection.implicit for connection in self._media.values())

    def media_connection(self, client_id: str) -> MediaConnection | None:
        return self._media.get(client_id)

    def media_info(self, client_id: str) -> dict[str, Any]:
        connection = self.media_connection(client_id)
        return connection.snapshot() if connection else {}

    def media_device_id(self, client_id: str) -> str:
        connection = self.media_connection(client_id)
        return connection.device_id if connection else ""

    def record_media_drop(self, client_id: str, kind: str) -> None:
        connection = self.media_connection(client_id)
        if connection:
            record = self._devices[connection.device_id]
            record.media_dropped[kind] = record.media_dropped.get(kind, 0) + 1

    async def send_context(self, payload: dict[str, Any], *, exclude_client: str = "") -> None:
        for connection in tuple(self._media.values()):
            if connection.client_id == exclude_client or not connection.caps.get("context_receiver"):
                continue
            try:
                await connection.ws.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass  # transport cleanup owns the disconnected socket

    def attach(self, session: DeviceChannelSession) -> DeviceChannelSession | None:
        record = self._devices.setdefault(session.device_id, DeviceRecord(session.device_id))
        previous = record.control
        record.control = session
        record.last_seen_ms = int(time.time() * 1000)
        if previous is not None and previous is not session:
            previous.fail_pending("replaced by a new device channel connection")
        return previous if previous is not session else None

    def detach(self, session: DeviceChannelSession) -> None:
        record = self._devices.get(session.device_id)
        if record and record.control is session:
            record.control = None
            record.declaration = None
            record.last_seen_ms = int(time.time() * 1000)
            # Media resource claims survive a control-channel interruption;
            # tools belong only to the live adapter declaration.
            self.touch()

    def store_declaration(self, declaration: DeviceDeclaration) -> bool:
        self._managed_ids.add(declaration.device_id)
        record = self._devices.setdefault(declaration.device_id, DeviceRecord(declaration.device_id))
        if record.declaration and record.declaration.digest == declaration.digest:
            return False
        record.declaration = declaration
        record.media_declaration = declaration
        record.last_seen_ms = int(time.time() * 1000)
        self._refresh_resources(record)
        # A deployed legacy media socket may refer to this control ID.
        for other in self._devices.values():
            if any(c.legacy_control_id == declaration.device_id for c in other.media.values()):
                self._refresh_resources(other)
        self.touch()
        return True

    def declaration(self, device_id: str) -> DeviceDeclaration | None:
        record = self._devices.get(str(device_id))
        return record.declaration if record else None

    def control_session(self, device_id: str) -> DeviceChannelSession | None:
        record = self._devices.get(str(device_id))
        return record.control if record else None

    session = control_session

    def is_protocol_managed(self, device_id: str) -> bool:
        return device_id in self._managed_ids

    def declaration_for_client(self, client_id: str) -> DeviceDeclaration | None:
        connection = self.media_connection(client_id)
        if not connection:
            return None
        return self.declaration(connection.device_id) or self.declaration(connection.legacy_control_id)

    def control_device_id_for(self, client_id: str) -> str:
        declaration = self.declaration_for_client(client_id)
        return declaration.device_id if declaration else self.media_device_id(client_id)

    def _refresh_resources(self, record: DeviceRecord) -> None:
        connection = next(iter(record.media.values()), None)
        declaration = record.declaration or record.media_declaration
        if declaration is None and connection:
            declaration = self.declaration(connection.legacy_control_id)
        if declaration:
            record.media_declaration = declaration
            providers = {**declaration.perception_map, **declaration.output_map}
        else:
            providers = legacy_peer_capabilities(connection.legacy_control_id if connection else "browser")
        defaults = {"input.image": "camera", "input.audio": "mic",
                    "input.text": "text", "output.audio": "speaker"}
        flags = {"input.image": "input_image", "input.audio": "input_audio",
                 "input.text": "input_text", "output.audio": "output_audio"}
        kinds = {"input.image": {"video", "image"}, "input.audio": {"audio"},
                 "input.text": {"text"}, "output.audio": {"audio"}}
        resources = {}
        for key, provider in providers.items():
            role = key.replace("perception.", "input.")
            if role not in defaults or (connection and connection.caps.get(flags[role]) is False):
                continue
            streams = sorted((stream.id for stream in declaration.media_streams
                              if stream.kind in kinds[role]
                              and stream.direction == ("device_to_venom" if role.startswith("input.") else "venom_to_device")),
                             ) if declaration else []
            resources[role] = DeviceResource(role, streams[0] if streams else defaults[role], resource_family(provider))
        if "input.audio" in resources and "input.text" not in resources:
            resources["input.text"] = DeviceResource("input.text", "text", resources["input.audio"].family)
        record.resources = resources

    def candidates(self, role: str, session_id: str = "default") -> list[DeviceRecord]:
        return sorted((record for record in self._devices.values()
                       if role in record.resources and any(session_id in c.sessions for c in record.media.values())),
                      key=lambda record: (record.connected_at_ms, record.device_id))

    def claimants(self, role: str, family: str = "") -> list[str]:
        role = role.replace("perception.", "input.")
        return [record.device_id for record in self.candidates(role)
                if not family or record.resources[role].family == family]

    def catalog_declarations(self) -> list[DeviceDeclaration]:
        return sorted((record.declaration for record in self._devices.values()
                       if record.declaration and (record.declaration.tools or record.declaration.capability_prompt
                                                  or record.declaration.device_prompt)), key=lambda item: item.device_id)

    def catalog_digest(self, *, selector: str = "") -> str:
        if self._catalog_provider:
            return self._catalog_provider()
        visible = [(d.device_id, [spec.__dict__ for spec in d.tools], d.capability_prompt, d.device_prompt)
                   for d in self.catalog_declarations()]
        return hashlib.sha256(json.dumps(visible, sort_keys=True, default=lambda value: sorted(value)).encode()).hexdigest()

    def _schedule_rebuild_if_catalog_changed(self) -> None:
        digest = self.catalog_digest()
        if digest != self._catalog_digest:
            self._catalog_digest = digest
            self._schedule_rebuild("catalog")

    def _schedule_rebuild(self, key: str) -> None:
        if self._rebuild_handler is None:
            return
        previous = self._rebuild_tasks.get(key)
        if previous and not previous.done():
            previous.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._rebuild_tasks[key] = loop.create_task(self._rebuild_later(key), name=f"device-registry-rebuild-{key}")

    async def _rebuild_later(self, key: str) -> None:
        try:
            await asyncio.sleep(self._debounce_sec)
        except asyncio.CancelledError:
            return
        # Never cancel an already-running stop/start when another change arrives.
        self._rebuild_tasks.pop(key, None)
        try:
            result = self._rebuild_handler(key)
            if asyncio.iscoroutine(result):
                await result
        except Exception as exc:
            print(f"[device-registry] rebuild failed: {type(exc).__name__}: {exc}", flush=True)

    def declaration_snapshot(self) -> dict[str, Any]:
        return {"connected": any(record.control for record in self._devices.values()), "devices": [
            {"device_id": d.device_id, "sdk_id": d.device_id, "profile": d.profile,
             "device_type": d.device_type, "connected": self.control_session(d.device_id) is not None,
             "tools": [spec.name for spec in d.tools], "digest": d.digest[:12],
             "manuals": [m.id for m in d.manuals], "media_streams": [s.id for s in d.media_streams]}
            for d in sorted((r.declaration for r in self._devices.values() if r.declaration), key=lambda d: d.device_id)]}

    def media_snapshot(self) -> dict[str, Any]:
        return {"connected": self.media_connected, "sessions": [c.snapshot() for c in self._media.values() if not c.implicit]}

    def snapshot(self) -> dict[str, Any]:
        return {"media": self.media_snapshot(), "declarations": self.declaration_snapshot(),
                "devices": {r.device_id: {
                    "connections": {**({"control": {"connection_id": r.control.connection_id}} if r.control else {}),
                                    **{c.client_id: c.snapshot() for c in r.media.values()}},
                    "resources": {role: resource.__dict__ for role, resource in r.resources.items()},
                    "connected_at_ms": r.connected_at_ms, "last_seen_ms": r.last_seen_ms}
                    for r in self._devices.values()},
                "claims": {r.device_id: r.claims() for r in self._devices.values() if r.media or r.declaration},
                "media_dropped": {r.device_id: dict(r.media_dropped) for r in self._devices.values() if r.media_dropped}}


device_registry = DeviceRegistry()
