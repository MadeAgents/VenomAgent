# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Device-side client for the same registration/media/tool protocol as native peers."""
from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
from pathlib import Path
import ssl
import time
from urllib.parse import urlsplit, urlunsplit

from .contracts import ToolCall, ToolResult

PROTOCOL = "venom-device/1"
LOCAL_BACKEND_CERT = Path(__file__).resolve().parents[2] / "backend" / "cert.pem"


def websocket_url(base_url: str, path: str) -> str:
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https", "ws", "wss"} or not parts.netloc:
        raise ValueError("Backend URL must use http(s) or ws(s)")
    scheme = "wss" if parts.scheme in {"https", "wss"} else "ws"
    return urlunsplit((scheme, parts.netloc, parts.path.rstrip("/") + path, "", ""))


def backend_ssl_context(backend_url: str, *, ca_cert: str | None = None) -> ssl.SSLContext | None:
    parts = urlsplit(websocket_url(backend_url, "/ws"))
    if parts.scheme != "wss":
        if ca_cert:
            raise ValueError("--ca-cert requires an HTTPS or WSS backend URL")
        return None
    if ca_cert:
        certificate = Path(ca_cert).expanduser()
        if not certificate.is_file():
            raise FileNotFoundError(f"Backend CA certificate not found: {certificate}")
        return ssl.create_default_context(cafile=str(certificate))
    context = ssl.create_default_context()
    if parts.hostname in {"localhost", "127.0.0.1", "::1"}:
        certificate = Path(os.environ.get("WATER_UI_SSL_CERTFILE") or LOCAL_BACKEND_CERT)
        if certificate.is_file():
            context.load_verify_locations(cafile=str(certificate))
    return context


class DeviceClient:
    def __init__(self, adapter, *, backend_url, device_id, profile, device_type, ca_cert=None):
        self.adapter = adapter
        self.backend_url = backend_url
        self.ssl_context = backend_ssl_context(backend_url, ca_cert=ca_cert)
        self.device_id = device_id
        self.profile = profile
        self.device_type = device_type
        self.description = adapter.describe()
        self.bindings = {binding.spec.name:binding for binding in self.description.tool_bindings}
        self.pending = {}
        self.tasks = {}
        self.latest_jpeg = None
        self.context = {}
        self.control = None
        self.media = None
        self._send_lock = asyncio.Lock()
        self._media_lock = asyncio.Lock()
        for binding in self.bindings.values():
            binding.handler.set_result_sink(self._result)

    def declaration(self):
        return self.description.declaration(
            device_id=self.device_id, profile=self.profile, device_type=self.device_type)

    async def _send(self, payload):
        async with self._send_lock:
            if self.control is not None:
                await self.control.send(json.dumps({"protocol":PROTOCOL,**payload},ensure_ascii=False))

    async def _send_media(self, payload):
        async with self._media_lock:
            if self.media is not None:
                await self.media.send(json.dumps({"protocol":PROTOCOL,"device_id":self.device_id,
                    "session_id":"default",**payload},ensure_ascii=False))

    async def _result(self, result: ToolResult):
        future = self.pending.get(result.call_id)
        if future is not None and not future.done():
            future.set_result(result)

    async def execute(self, package):
        call_id = str(package.get("call_id") or "")
        name = str(package.get("tool") or "")
        binding = self.bindings.get(name)
        if binding is None:
            await self._send(dict(type="tool_result",call_id=call_id,ok=False,error="unknown_device_tool"))
            return
        future = asyncio.get_running_loop().create_future()
        self.pending[call_id] = future
        try:
            call = ToolCall(call_id=call_id,session_id=str(package.get("session_id") or "default"),
                name=name,arguments=dict(package.get("arguments") or {}),timestamp_ms=int(time.time()*1000))
            dispatch = binding.handler.schedule(call)
            if dispatch.status != "accepted":
                result = ToolResult(call_id=call_id,tool_name=name,status="failed",error=dispatch.reason)
            else:
                timeout = min(binding.spec.timeout_ms,int(package.get("timeout_ms") or binding.spec.timeout_ms))/1000
                try:
                    result = await asyncio.wait_for(asyncio.shield(future),timeout)
                except asyncio.TimeoutError:
                    await self._cancel_handler(binding.handler,call_id)
                    result = ToolResult(call_id=call_id,tool_name=name,status="failed",error="device_execution_timeout")
            await self._send(dict(type="tool_result",call_id=call_id,session_id=call.session_id,
                ok=result.status=="completed",device_confirmed=True,
                result={**result.details,"status":result.status,"content":result.content},error=result.error))
        except asyncio.CancelledError:
            await self._cancel_handler(binding.handler,call_id)
            await self._send(dict(type="tool_result",call_id=call_id,ok=False,error="cancelled",
                result={"status":"cancelled"},device_confirmed=True))
            raise
        finally:
            self.pending.pop(call_id,None)

    async def _cancel_handler(self, handler, call_id):
        cancel = getattr(handler,"cancel",None)
        if callable(cancel):
            value = cancel(call_id)
            if inspect.isawaitable(value):
                await value

    async def _read_control(self):
        async for raw in self.control:
            message = json.loads(raw)
            call_id = str(message.get("call_id") or "")
            if message.get("type")=="tool_call":
                if call_id in self.tasks:
                    continue
                task = asyncio.create_task(self.execute(message),name=f"device-call-{call_id}")
                self.tasks[call_id]=task
                task.add_done_callback(lambda done,key=call_id:self._call_finished(key,done))
            elif message.get("type")=="tool_cancel":
                task = self.tasks.get(call_id)
                if task is not None:
                    task.cancel()

    def _call_finished(self, call_id, task):
        self.tasks.pop(call_id,None)
        if not task.cancelled() and task.exception() is not None:
            print(f"[device] tool failed: {type(task.exception()).__name__}",flush=True)

    async def _read_media(self):
        async for raw in self.media:
            if isinstance(raw,bytes):
                continue
            message = json.loads(raw)
            kind = message.get("type")
            if kind=="device_context":
                if message.get("image"):
                    self.latest_jpeg=base64.b64decode(message["image"])
                self.context=message
            elif kind=="face_overlay":
                method = getattr(self.adapter,"accept_face_annotation",None)
                if callable(method):
                    method(message.get("payload") or message)
            elif kind=="sensor":
                accept = getattr(self.adapter,"accept_sensor",None)
                if callable(accept):
                    accept(message)

    async def _publish_state(self):
        while True:
            state = getattr(self.adapter,"state",None)
            body = state.snapshot() if state is not None and hasattr(state,"snapshot") else {}
            if hasattr(self.adapter,"pose_snapshot"):
                body["pose"]=self.adapter.pose_snapshot()
            body["summary"]=self.adapter.describe_state() if hasattr(self.adapter,"describe_state") else ""
            await self._send_media(dict(type="media_packet",source_ts=int(time.time()*1000),streams=[],body_state=body))
            await asyncio.sleep(0.25)

    async def _publish_capture(self, port):
        async for event in port.events():
            if event.type!="image":
                continue
            await self._send_media(dict(type="media_packet",source_ts=event.timestamp_ms,body_state=event.state,
                streams=[dict(stream_id="camera",kind="video",encoding="jpeg",data=base64.b64encode(event.payload["data"]).decode())]))

    async def run_once(self):
        from websockets.asyncio.client import connect
        from urllib.parse import quote
        options = {"max_size": 16 * 1024 * 1024}
        if self.ssl_context is not None:
            options["ssl"] = self.ssl_context
        async with connect(websocket_url(self.backend_url,"/ws/device/"+quote(self.device_id,safe="")),**options) as control:
            self.control=control
            await self._send(dict(type="device_register",device=self.declaration()))
            welcome=json.loads(await control.recv())
            if not welcome.get("ok"):
                raise RuntimeError(str(welcome.get("reason") or "device registration rejected"))
            async with connect(websocket_url(self.backend_url,"/ws"),**options) as media:
                self.media=media
                await self._send_media(dict(type="media_hello",sdk_id=self.profile,
                    caps={"context_receiver":True,"output_audio":False,
                          "input_image":bool(self.description.capture_ports),"input_audio":False}))
                tasks=[asyncio.create_task(fn()) for fn in (self._read_control,self._read_media,self._publish_state)]
                tasks += [asyncio.create_task(self._publish_capture(port)) for port in self.description.capture_ports]
                try:
                    done,_=await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                finally:
                    running = (*tasks,*tuple(self.tasks.values()))
                    for task in running:
                        task.cancel()
                    await asyncio.gather(*running,return_exceptions=True)
                    self.control=self.media=None

    async def run(self):
        try:
            connect = getattr(self.adapter,"connect",None)
            if callable(connect):
                try:
                    await connect()
                except Exception:
                    reconnect = getattr(self.adapter,"start_background_reconnect",None)
                    if not callable(reconnect):
                        raise
                    reconnect()
            while True:
                try:
                    await self.run_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    print(f"[device] disconnected: {type(exc).__name__}: {exc}; retrying",flush=True)
                    await asyncio.sleep(2)
        finally:
            await self.adapter.shutdown()
