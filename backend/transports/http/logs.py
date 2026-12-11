# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Read-only diagnostic log endpoints."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse


def create_logs_router(root_dir: Path) -> APIRouter:
    router = APIRouter(prefix="/logs")

    @router.get("/publish")
    async def get_publish_log(date: str = "", tail: int = 200) -> JSONResponse:
        date_str = date or datetime.now().strftime("%Y-%m-%d")
        log_path = root_dir / "data" / "logs" / date_str / "publish.jsonl"
        if not log_path.exists():
            return JSONResponse({"entries": [], "date": date_str, "path": str(log_path)})
        entries: list[dict[str, Any]] = []
        try:
            with log_path.open("r", encoding="utf-8") as fh:
                lines = fh.readlines()
            for line in lines[-tail:]:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    entries.append({"raw": line})
        except Exception as exc:
            return JSONResponse({"error": str(exc), "date": date_str}, status_code=500)
        return JSONResponse({"entries": entries, "date": date_str, "count": len(entries)})

    @router.get("/dates")
    async def get_log_dates() -> JSONResponse:
        logs_root = root_dir / "data" / "logs"
        if not logs_root.exists():
            return JSONResponse({"dates": []})
        dates = [
            entry.name
            for entry in sorted(logs_root.iterdir(), reverse=True)
            if entry.is_dir() and (entry / "publish.jsonl").exists()
        ]
        return JSONResponse({"dates": dates[:30]})

    return router
