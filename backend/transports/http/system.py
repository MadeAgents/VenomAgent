# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""HTTP routes for backend lifecycle and configuration use cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse


def create_system_router(
    *,
    frontend_dir: Path,
    status_payload: Callable[..., dict[str, Any]],
    start_agent: Callable[[], Awaitable[JSONResponse]],
    stop_agent: Callable[[], Awaitable[JSONResponse]],
    update_config: Callable[[dict[str, Any]], Awaitable[JSONResponse]],
) -> APIRouter:
    router = APIRouter()

    @router.get("/")
    async def index() -> FileResponse:
        return FileResponse(frontend_dir / "index.html")

    @router.get("/status")
    async def status() -> JSONResponse:
        return JSONResponse(status_payload(include_perception=True))

    router.add_api_route("/start", start_agent, methods=["POST"])
    router.add_api_route("/stop", stop_agent, methods=["POST"])
    router.add_api_route("/config", update_config, methods=["POST"])
    return router
