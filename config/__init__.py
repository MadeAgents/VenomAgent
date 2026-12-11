# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import stat
from io import StringIO
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from dotenv.parser import parse_stream
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

EmbodimentId = str


def load_environment(
    path: str | Path | None = None,
    *,
    override: bool = True,
) -> bool:
    env_path = _project_path(path) if path is not None else DEFAULT_ENV_FILE
    from .memory_namespace import configure_namespace
    namespace = configure_namespace(env_path)
    text = env_path.read_text(encoding="utf-8") if env_path.is_file() else ""
    # A copied .env must not transfer device identity. Preserve dotenv's original
    # quoting/multiline syntax, but discard namespace assignments (including export).
    shared = "".join(binding.original.string for binding in parse_stream(StringIO(text))
                     if binding.key != "MEMORY_NAMESPACE")
    # Put the effective value first so ${MEMORY_NAMESPACE} references, including
    # VENOM_SESSION_ID, resolve consistently for both override modes.
    return load_dotenv(stream=StringIO(f"MEMORY_NAMESPACE={namespace}\n" + shared), override=override)


def project_config_path() -> Path:
    configured = str(os.environ.get("VENOM_CONFIG_PATH") or "").strip()
    return _project_path(configured) if configured else DEFAULT_PROJECT_CONFIG


def config_root() -> Path:
    return project_config_path().resolve().parent


def load_project_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = (_project_path(path) if path is not None else project_config_path()).resolve()
    try:
        metadata = config_path.stat()
    except FileNotFoundError:
        raise FileNotFoundError(f"Project config not found: {config_path}") from None
    if not stat.S_ISREG(metadata.st_mode):
        raise FileNotFoundError(f"Project config not found: {config_path}")
    signature = (metadata.st_mtime_ns, metadata.st_ctime_ns, metadata.st_size, metadata.st_ino)
    # Reuse parsed YAML across configuration readers until the source changes,
    # but retain independent mutable results for every caller.
    return deepcopy(_load_project_config_cached(config_path, signature))


@lru_cache(maxsize=8)
def _load_project_config_cached(config_path: Path, signature: tuple[int, ...]) -> dict[str, Any]:
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {config_path}")
    return value


class LLMRoleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str


class BrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    vl: LLMRoleConfig = Field(
        default_factory=lambda: LLMRoleConfig(
            provider="deepseek",
            model="deepseek-flash",
        )
    )


class VisualBufferRuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_frames: int = Field(default=60, ge=1, le=600)
    max_age_ms: int = Field(default=3_000, ge=100, le=60_000)


class ContextCacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: Literal["rolling", "epoch"] = "epoch"
    soft_images: int = Field(default=25, ge=2, le=199)
    keep_images: int = Field(default=5, ge=1, le=198)
    max_events: int = Field(default=80, ge=4, le=1000)
    summary_enabled: bool = True
    request_image_reserve: int = Field(default=8, ge=1, le=100)


class InteractionBrainInputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    visual_frames_per_turn: int = Field(default=3, ge=1, le=60)
    retained_history_frames: int = Field(default=40, ge=1, le=200)
    context_cache: ContextCacheConfig = Field(default_factory=ContextCacheConfig)

    @model_validator(mode="after")
    def validate_cache_budget(self) -> "InteractionBrainInputConfig":
        cache = self.context_cache
        if cache.policy == "epoch" and not 0 < cache.keep_images < cache.soft_images < self.retained_history_frames:
            raise ValueError("require keep_images < soft_images < retained_history_frames")
        if cache.policy == "epoch" and cache.request_image_reserve < self.visual_frames_per_turn + 1:
            raise ValueError("request_image_reserve must include the current clip and floorplan")
        return self


class VisualBrainInputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    history_frames_per_source: int = Field(default=6, ge=1, le=12)
    history_frames_total: int = Field(default=24, ge=1, le=128)
    history_max_bytes: int = Field(default=16777216, ge=1024, le=134217728)
    history_max_age_sec: float = Field(default=120, gt=0, le=3600, allow_inf_nan=False)
    event_history_limit: int = Field(default=8, ge=1, le=64)
    event_history_ttl_sec: float = Field(default=60, gt=0, le=3600, allow_inf_nan=False)
    interval_sec: float = Field(default=1.0, ge=0.1, le=60, allow_inf_nan=False)
    focused_interval_sec: float = Field(default=0.5, ge=0.1, le=60, allow_inf_nan=False)
    image_max_side: int = Field(default=384, ge=64, le=2048)
    focused_image_max_side: int = Field(default=768, ge=64, le=2048)


class BrainInputRuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    visual_buffer: VisualBufferRuntimeConfig = Field(
        default_factory=VisualBufferRuntimeConfig
    )
    interaction: InteractionBrainInputConfig = Field(
        default_factory=InteractionBrainInputConfig
    )
    visual: VisualBrainInputConfig = Field(default_factory=VisualBrainInputConfig)


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    proactive_enabled: bool = True
    memory_search_enabled: bool = False
    model_type: Literal["vl"] = "vl"
    protected_on_unprotected: Literal["preempt", "pending"] = "preempt"
    visual_frame_timeout_sec: float = Field(default=10.0, gt=0)
    heartbeat_sec: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    task_review_interval_sec: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    active_mission_review_interval_sec: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    todo_enabled: bool = True
    interrupt_on_speech_start: bool = False
    todo_review_interval_sec: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    brain_input: BrainInputRuntimeConfig = Field(
        default_factory=BrainInputRuntimeConfig
    )


class TTSConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    send_to_robot: bool = True
    voice: str = "Ethan"
    provider: Literal["qwen", "cosyvoice-local"] = "qwen"
    base_url: str = ""
    voice_mode: Literal["nonstream", "audio_stream", "text_stream"] = "nonstream"

    @model_validator(mode="before")
    @classmethod
    def migrate_voice_mode(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        # Accept deployment files from the previous streaming branches.
        if "cosyvoice_mode" in data:
            data.setdefault("voice_mode", data.pop("cosyvoice_mode"))
        legacy = {key: data.pop(key) for key in ("cosyvoice_stream", "cosyvoice_text_stream") if key in data}
        for key, flag in legacy.items():
            legacy[key] = TypeAdapter(bool).validate_python(flag)
        if legacy and "voice_mode" not in data:
            data["voice_mode"] = (
                "text_stream" if legacy.get("cosyvoice_text_stream")
                else "audio_stream" if legacy.get("cosyvoice_stream") else "nonstream"
            )
        return data

    @property
    def cosyvoice_mode(self) -> str:
        """Compatibility for callers using the previous provider-specific name."""
        return self.voice_mode


class ControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tts: TTSConfig = Field(default_factory=TTSConfig)


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = "openai-compatible"
    model: str
    dimension: int = Field(gt=0)


class FrameStoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # auto: MongoDB when MONGODB_URI is set, otherwise the embedded on-disk store.
    provider: Literal["auto", "mongodb", "local"] = "auto"


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hybrid_min_score: float = Field(default=0.02, ge=0)


class SummaryMergeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_source_chunks: int = Field(default=128, ge=1)


class MemoryRuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    llm: LLMRoleConfig = Field(
        default_factory=lambda: LLMRoleConfig(
            provider="deepseek",
            model="deepseek-flash",
        )
    )
    embedding: EmbeddingConfig
    frame_store: FrameStoreConfig = Field(default_factory=FrameStoreConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    summary_merge: SummaryMergeConfig = Field(default_factory=SummaryMergeConfig)


@dataclass(frozen=True)
class MilvusConnectionConfig:
    uri: str
    db_name: str
    token: str = ""
    user: str = ""
    password: str = ""

    def client_kwargs(self) -> dict[str, str]:
        values = {"uri": self.uri, "db_name": self.db_name}
        if self.token:
            values["token"] = self.token
        elif self.user and self.password:
            values["user"] = self.user
            values["password"] = self.password
        return values


@dataclass(frozen=True)
class FaceIdentityServiceConfig:
    profile: str
    url: str


def face_identity_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether the agent talks to a FaceIdentity service at all.

    ``FACE_IDENTITY_ENABLED`` (1/0) wins, then ``face_identity.enabled`` in the
    project YAML (true / false / auto). ``auto`` enables it only when a service
    was selected with ``FACE_IDENTITY_PROFILE``, so a deployment without the
    service does not keep dialling a placeholder address.
    """

    values = os.environ if env is None else env
    explicit = str(values.get("FACE_IDENTITY_ENABLED") or "").strip().lower()
    if explicit:
        return explicit not in {"0", "false", "no", "off", "disabled"}
    configured = _section("face_identity").get("enabled", "auto")
    if isinstance(configured, bool):
        return configured
    mode = str(configured or "auto").strip().lower()
    if mode != "auto":
        return mode not in {"0", "false", "no", "off", "disabled"}
    return bool(str(values.get("FACE_IDENTITY_PROFILE") or "").strip())


def load_face_identity_service_config(
    env: Mapping[str, str] | None = None,
) -> FaceIdentityServiceConfig:
    """Resolve one FaceIdentity service for HTTP, WebSocket and monitor."""
    values = os.environ if env is None else env
    section = _section("face_identity")
    profiles = section.get("profiles")
    if not isinstance(profiles, Mapping) or not profiles:
        raise ValueError("Project config face_identity.profiles must be a mapping")

    explicit = str(values.get("FACE_IDENTITY_PROFILE") or "").strip().lower()
    selected = explicit or str(section.get("default_profile") or "production").strip().lower()

    if selected not in profiles:
        available = ", ".join(sorted(str(name) for name in profiles))
        raise ValueError(
            f"FACE_IDENTITY_PROFILE {selected!r} is not configured; "
            f"available profiles: {available}"
        )
    profile_config = profiles.get(selected)
    if not isinstance(profile_config, Mapping):
        raise ValueError(
            f"Project config face_identity.profiles.{selected} must be a mapping"
        )
    url = str(profile_config.get("url") or "").strip().rstrip("/")
    if not url:
        raise ValueError(
            f"Project config face_identity.profiles.{selected}.url is required"
        )
    if not url.startswith(("http://", "https://", "ws://", "wss://")):
        raise ValueError(
            f"FaceIdentity profile {selected!r} URL must use http, https, ws or wss"
        )
    return FaceIdentityServiceConfig(
        profile=selected,
        url=url,
    )


def load_brain_config() -> BrainConfig:
    """The brain model. ``BRAIN_VL_MODEL`` (or ``DEEPSEEK_MODEL``) overrides the YAML model name."""
    config = BrainConfig.model_validate(_section("brain"))
    vl_model = str(os.environ.get("BRAIN_VL_MODEL") or os.environ.get("DEEPSEEK_MODEL") or "").strip()
    if not vl_model:
        return config
    return config.model_copy(update={"vl": config.vl.model_copy(update={"model": vl_model})})


def load_runtime_config() -> RuntimeConfig:
    values = dict(_section("runtime"))
    interruption = os.environ.get("VENOM_INTERRUPT_ON_SPEECH_START")
    if interruption is not None:
        values["interrupt_on_speech_start"] = interruption
    return RuntimeConfig.model_validate(values)


def load_control_config() -> ControlConfig:
    values = dict(_section("control"))
    send_to_robot = os.environ.get("VENOM_SEND_TTS_TO_ROBOT")
    if send_to_robot is not None:
        values["tts"] = {**values.get("tts", {}), "send_to_robot": send_to_robot}
    # Deployment selection may live in .env: TTS_PROVIDER picks the engine.
    provider = str(os.environ.get("TTS_PROVIDER") or "").strip().lower()
    if provider:
        values["tts"] = {**values.get("tts", {}), "provider": provider}
    return ControlConfig.model_validate(values)


def memory_backend_name(env: Mapping[str, str] | None = None) -> str:
    """Session memory store: explicit choice, else Milvus only when it is configured.

    ``VENOM_SESSION_MEMORY_BACKEND`` (``milvus`` or ``local``) always wins. Without
    it, a configured ``MILVUS_URI`` selects Milvus and its absence selects the
    embedded local store, so a keys-only deployment needs no database.
    """

    values = os.environ if env is None else env
    explicit = str(values.get("VENOM_SESSION_MEMORY_BACKEND") or "").strip().lower()
    if explicit:
        return explicit
    return "milvus" if str(values.get("MILVUS_URI") or "").strip() else "local"


def frame_store_provider(env: Mapping[str, str] | None = None) -> str:
    """Image store: ``memory.frame_store.provider``, where ``auto`` follows ``MONGODB_URI``."""

    values = os.environ if env is None else env
    configured = load_memory_runtime_config().frame_store.provider
    if configured != "auto":
        return configured
    return "mongodb" if str(values.get("MONGODB_URI") or "").strip() else "local"


def load_memory_runtime_config() -> MemoryRuntimeConfig:
    memory = _section("memory")
    embedding = memory.get("embedding")
    runtime_fields: dict[str, Any] = {
        key: memory[key]
        for key in ("llm", "frame_store", "retrieval", "summary_merge")
        if key in memory
    }
    if embedding is not None:
        runtime_fields["embedding"] = embedding
    config = MemoryRuntimeConfig.model_validate(runtime_fields)
    model = str(os.environ.get("MEMORY_MODEL") or os.environ.get("DEEPSEEK_MODEL") or "").strip()
    if not model:
        return config
    return config.model_copy(update={"llm": config.llm.model_copy(update={"model": model})})


def load_milvus_connection_config(
    env: Mapping[str, str] | None = None,
) -> MilvusConnectionConfig:
    values = os.environ if env is None else env
    uri = str(values.get("MILVUS_URI") or "http://localhost:19530").strip()
    db_name = str(values.get("MILVUS_DB") or "default").strip()
    token = str(values.get("MILVUS_TOKEN") or "")
    user = str(values.get("MILVUS_USER") or "").strip()
    password = str(values.get("MILVUS_PASSWORD") or "")

    if token:
        return MilvusConnectionConfig(uri=uri, db_name=db_name, token=token)
    if bool(user) != bool(password):
        missing = "MILVUS_PASSWORD" if user else "MILVUS_USER"
        raise ValueError(
            "Milvus username/password authentication is incomplete: "
            f"{missing} is required"
        )
    return MilvusConnectionConfig(
        uri=uri,
        db_name=db_name,
        user=user,
        password=password,
    )


def load_sdk_config(
    sdk_id: str,
    *,
    package: str,
    parser: Callable[[Mapping[str, Any]], Any],
    config_dir: str | Path | None = None,
    include_user_override: bool = True,
) -> Any:
    normalized = str(sdk_id or "").strip()
    if not normalized:
        raise ValueError("sdk_id is required")
    default_resource = resources.files(package).joinpath("default.yaml")
    if not default_resource.is_file():
        raise FileNotFoundError(
            f"SDK {normalized} must provide {package}/default.yaml"
        )
    defaults = _read_yaml(
        default_resource.read_text(encoding="utf-8"),
        source=f"{package}/default.yaml",
    )
    if defaults.get("version") != 1:
        raise ValueError(f"SDK {normalized} default.yaml must declare version: 1")

    merged = defaults
    if include_user_override:
        root = _project_path(config_dir) if config_dir is not None else config_root()
        override_path = root / "sdk" / f"{normalized}.yaml"
        if override_path.is_file():
            override = _read_yaml(
                override_path.read_text(encoding="utf-8"),
                source=str(override_path),
            )
            if override.get("version") != defaults["version"]:
                raise ValueError(
                    f"SDK {normalized} config version must be {defaults['version']}"
                )
            _reject_unknown_keys(override, defaults, path=normalized)
            merged = _deep_merge(defaults, override)
    return parser(merged)


def resolve_embodiment_identity(
    *,
    override: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Canonical identity selection.

    Precedence: explicit override > ``VENOM_EMBODIMENT`` > yaml
    ``embodiment.identity`` > ``browser``.
    """

    values = os.environ if env is None else env
    explicit = str(override or values.get("VENOM_EMBODIMENT") or "").strip().lower()
    if explicit:
        return explicit
    embodiment = load_project_config().get("embodiment", {})
    if not isinstance(embodiment, Mapping):
        raise TypeError("Project config embodiment must be a mapping")
    configured = embodiment.get("identity", embodiment.get("active", "browser"))
    return str(configured or "browser").strip().lower()


def embodiment_id() -> str:
    selected = resolve_embodiment_identity()
    if not selected:
        raise ValueError("Deployment profile must be non-empty")
    return selected


def selected_device_id(identity: str | None = None) -> str:
    """Select a physical device ID, falling back to the deployment profile."""

    selected = str(os.environ.get("VENOM_DEVICE_ID") or identity or embodiment_id()).strip()
    return selected


def runtime_session_id(
    identity: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the single Runtime session selected for this process.

    A deployment may override the session independently, but the normal
    single-device path deliberately follows ``VENOM_EMBODIMENT``.  This keeps
    capture events, source-less proactive turns, tool calls and Memory on one
    timeline instead of leaking internal turns into the legacy ``default``
    bucket.
    """

    values = os.environ if env is None else env
    configured = str(values.get("VENOM_SESSION_ID") or "").strip()
    if configured:
        return configured
    return str(identity or embodiment_id()).strip().lower()


def video_source() -> str:
    from .connection_defaults import resource_family
    return resource_family(_capability_provider("perception.image")) or "device"


def audio_source() -> str:
    from .connection_defaults import resource_family
    return resource_family(_capability_provider("perception.audio")) or "device"


def browser_playback_enabled() -> bool:
    from .connection_defaults import resource_family
    return resource_family(_capability_provider("output.audio")) == "browser"


def browser_audio_enabled() -> bool:
    """Whether water-ui may uplink microphone PCM."""

    return audio_source() == "browser"


def browser_media_enabled() -> bool:
    embodiment = load_project_config().get("embodiment", {})
    if not isinstance(embodiment, Mapping):
        raise TypeError("Project config embodiment must be a mapping")
    capabilities = embodiment.get("capabilities", {})
    if isinstance(capabilities, Mapping) and capabilities:
        return any(
            str(provider).startswith("browser.") for provider in capabilities.values()
        )
    defaults = _deployment_default_capabilities(embodiment_id())
    return any(str(provider).startswith("browser.") for provider in defaults.values())


def _capability_provider(capability: str) -> str:
    embodiment = load_project_config().get("embodiment", {})
    if not isinstance(embodiment, Mapping):
        raise TypeError("Project config embodiment must be a mapping")
    capabilities = embodiment.get("capabilities", {})
    if isinstance(capabilities, Mapping) and capabilities:
        return str(capabilities.get(capability) or "")
    defaults = _deployment_default_capabilities(resolve_embodiment_identity())
    return str(defaults.get(capability) or "")




def _section(name: str) -> dict:
    project = load_project_config()
    section = project.get(name, {})
    if not isinstance(section, dict):
        raise TypeError(f"Project config {name} must be a mapping")
    return section


def _project_path(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


def _read_yaml(text: str, *, source: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {source}")
    return value


def _reject_unknown_keys(
    override: Mapping[str, Any],
    defaults: Mapping[str, Any],
    *,
    path: str,
) -> None:
    for key, value in override.items():
        current_path = f"{path}.{key}"
        if key not in defaults:
            raise ValueError(f"Unknown SDK config field: {current_path}")
        default_value = defaults[key]
        if isinstance(value, Mapping) and isinstance(default_value, Mapping):
            _reject_unknown_keys(value, default_value, path=current_path)


def _deep_merge(
    defaults: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(dict(defaults))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


__all__ = [
    "BrainConfig",
    "ControlConfig",
    "DEFAULT_ENV_FILE",
    "DEFAULT_PROJECT_CONFIG",
    "EmbeddingConfig",
    "EmbodimentId",
    "FrameStoreConfig",
    "LLMRoleConfig",
    "MemoryRuntimeConfig",
    "MilvusConnectionConfig",
    "PROJECT_ROOT",
    "RetrievalConfig",
    "RuntimeConfig",
    "TTSConfig",
    "audio_source",
    "browser_audio_enabled",
    "browser_media_enabled",
    "browser_playback_enabled",
    "selected_device_id",
    "config_root",
    "embodiment_id",
    "face_identity_enabled",
    "frame_store_provider",
    "load_brain_config",
    "load_control_config",
    "load_environment",
    "load_memory_runtime_config",
    "load_milvus_connection_config",
    "load_project_config",
    "load_runtime_config",
    "load_sdk_config",
    "memory_backend_name",
    "project_config_path",
    "resolve_embodiment_identity",
    "video_source",
]


def _deployment_default_capabilities(identity: str) -> dict[str,str]:
    from .connection_defaults import default_capabilities
    return default_capabilities(identity)
