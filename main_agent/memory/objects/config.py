# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Object storage/observation settings and shared capture-location configuration."""
from __future__ import annotations
import os
from dataclasses import dataclass, field, fields


@dataclass
class ObjectMemoryConfig:
    enabled: bool = False
    backend: str = "sqlite"
    batch_size: int = 64
    batch_bytes: int = 2 * 1024 * 1024
    recall_limit: int = 100
    storage_timeout_sec: float = 10.0
    query_timeout_sec: float = 3.0
    record_cache_size: int = 1024
    record_cache_bytes: int = 16 * 1024 * 1024
    embedding_cache_bytes: int = 32 * 1024 * 1024
    max_pending_writes: int = 8
    database_path: str = ""
    environment_id: str = ""
    map_id: str = ""
    source_id: str = ""
    allowed_sources: list[str] = field(default_factory=list)
    model_timeout_sec: float = 30.0
    # None follows the shared image bounds; explicit values affect only objects.
    image_max_width: int | None = None
    image_max_height: int | None = None
    object_limit: int = 64
    history_nearby_limit: int = 32
    history_recent_limit: int = 32
    history_total_limit: int = 48
    history_recent_window_sec: int = 1800
    history_max_chars: int = 6000
    history_location_sample_limit: int = 4
    seen_refresh_interval_sec: int = 600
    # Shared with person capture locations; these do not bind objects to map points.
    navigation_fields: dict[str, str] = field(default_factory=dict)
    navigation_values: dict[str, dict[str, str]] = field(default_factory=dict)
    location_max_age_ms: int = 2000
    nearby_radius_m: float = 1.5
    pois: dict[str, dict] = field(default_factory=dict)
    test_mode: bool = False

    def __post_init__(self):
        for key in ("history_nearby_limit", "history_recent_limit", "history_total_limit", "history_recent_window_sec",
                    "history_max_chars", "history_location_sample_limit", "seen_refresh_interval_sec"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")


def load_object_config() -> ObjectMemoryConfig:
    from config import load_project_config, resolve_embodiment_identity, runtime_session_id
    raw = dict((load_project_config().get("memory") or {}).get("objects") or {})
    if "MEMORY_OBJECTS_ENABLED" in os.environ:
        raw["enabled"] = os.environ["MEMORY_OBJECTS_ENABLED"].lower() in {"1", "true", "yes"}
    if "MEMORY_OBJECTS_BACKEND" in os.environ:
        raw["backend"] = os.environ["MEMORY_OBJECTS_BACKEND"]
    # auto: Milvus only when it is configured; otherwise the embedded SQLite index.
    if str(raw.get("backend") or "auto").strip().lower() == "auto":
        raw["backend"] = "milvus" if os.environ.get("MILVUS_URI", "").strip() else "sqlite"
    identity = resolve_embodiment_identity()
    session_id = runtime_session_id(identity)
    # Only these deployment identity placeholders are supported. Explicit
    # locations and source restrictions retain their original values.
    if raw.get("environment_id") == "${MEMORY_NAMESPACE}":
        from main_agent.memory.storage.namespace import memory_namespace
        raw["environment_id"] = memory_namespace() or session_id
    if raw.get("allowed_sources"):
        raw["allowed_sources"] = [source.replace("${VENOM_SESSION_ID}", session_id)
                                  for source in raw["allowed_sources"]]
    browser = identity == "browser"
    if browser and not raw.get("source_id") and not raw.get("allowed_sources"):
        raw["allowed_sources"] = ["browser:" + runtime_session_id("browser")]
    # Fixtures can only be enabled by an explicit in-process replay configuration.
    raw.pop("test_mode", None)
    allowed = {item.name for item in fields(ObjectMemoryConfig)}
    return ObjectMemoryConfig(**{key: value for key, value in raw.items() if key in allowed})
