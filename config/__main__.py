# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Print the deployment choices the current .env and project YAML resolve to.

Run ``python -m config`` from the project root. Nothing here opens a network
connection, and key values are never printed: only whether each one is set.
The exit status is 1 when a service selected by the configuration has no key.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from config import (
    embodiment_id,
    face_identity_enabled,
    frame_store_provider,
    load_brain_config,
    load_control_config,
    load_environment,
    load_face_identity_service_config,
    load_memory_runtime_config,
    memory_backend_name,
    project_config_path,
)
from config.connection_defaults import default_capabilities
from config.map_assets import load_map, maps_dir

def _is_set(name: str) -> bool:
    return bool(str(os.environ.get(name) or "").strip())


def _redact_uri(uri: str) -> str:
    """Mask embedded credentials (user:pass@) before printing a service URI."""
    raw = str(uri or "").strip()
    if not raw or "@" not in raw:
        return raw
    try:
        parts = urlsplit(raw)
        if parts.username is None and parts.password is None:
            return raw
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"***@{host}:{parts.port}" if parts.port is not None else f"***@{host}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return "***"


def _resolve_executable(value: str) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    found = shutil.which(raw)
    if found:
        return found
    candidate = Path(raw)
    if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
        return str(candidate)
    return None


def _key_state(*names: str) -> tuple[str, bool]:
    """Describe which of the acceptable keys is present."""

    present = [name for name in names if _is_set(name)]
    if present:
        return f"{present[0]} is set", True
    return f"MISSING: set {' or '.join(names)}", False


def main() -> int:
    load_environment(override=False)
    from main_agent.memory.objects.config import load_object_config
    from main_agent.memory.storage.namespace import namespaced_memory_root
    from main_agent.perception.config import load_perception_config

    problems = 0          # the agent cannot answer without these
    speech_problems = 0   # voice and vector search degrade without these
    rows: list[tuple[str, str]] = []

    identity = embodiment_id()
    media = default_capabilities(identity)
    rows.append(("config file", str(project_config_path())))
    rows.append(("embodiment", f"{identity}  (camera: {media.get('perception.image')}, "
                               f"microphone: {media.get('perception.audio')}, speaker: {media.get('output.audio')})"))

    endpoint = _redact_uri(str(os.environ.get("DEEPSEEK_BASE_URL") or "").strip() or "https://api.deepseek.com")
    state, ok = _key_state("DEEPSEEK_API_KEY")
    problems += not ok
    brain = load_brain_config().vl
    memory = load_memory_runtime_config()
    rows.append(("brain model", f"{brain.provider} / {brain.model} @ {endpoint}  [{state}]"))
    rows.append(("memory model", f"{memory.llm.provider} / {memory.llm.model} @ {endpoint}  [{state}]"))

    embedding = memory.embedding
    if embedding.provider.lower() == "dashscope":
        state, ok = _key_state("EMBEDDING_DASHSCOPE_API_KEY", "DASHSCOPE_API_KEY")
    else:
        state, ok = _key_state("EMBEDDING_API_KEY")
        ok = ok and _is_set("EMBEDDING_BASE_URL")
        state = state if _is_set("EMBEDDING_BASE_URL") else "MISSING: set EMBEDDING_BASE_URL"
    speech_problems += not ok
    rows.append(("embedding", f"{embedding.provider} / {embedding.model} ({embedding.dimension}d)  [{state}]"))

    asr = load_perception_config().asr
    if not asr.enabled:
        rows.append(("speech recognition", "disabled (perception.asr.enabled: false)"))
    elif asr.provider == "doubao-realtime":
        ok = _is_set("DOUBAO_ASR_API_KEY") or (_is_set("DOUBAO_ASR_APP_ID") and _is_set("DOUBAO_ASR_ACCESS_TOKEN"))
        speech_problems += not ok
        rows.append(("speech recognition", "doubao-realtime  [" + (
            "Doubao ASR credentials are set" if ok
            else "MISSING: set DOUBAO_ASR_API_KEY, or DOUBAO_ASR_APP_ID and DOUBAO_ASR_ACCESS_TOKEN") + "]"))
    else:
        state, ok = _key_state("DASHSCOPE_API_KEY")
        speech_problems += not ok
        rows.append(("speech recognition", f"qwen-realtime / {asr.qwen.model}  [{state}]"))
    rows.append(("ASR hotwords", f"{len(asr.doubao.hotwords)} configured"))

    tts = load_control_config().tts
    if not tts.enabled:
        rows.append(("speech synthesis", "disabled (control.tts.enabled: false)"))
    elif tts.provider == "cosyvoice-local":
        url = str(os.environ.get("COSYVOICE_BASE_URL") or tts.base_url or "").strip()
        speech_problems += not url
        rows.append(("speech synthesis", f"cosyvoice-local @ {_redact_uri(url) if url else 'MISSING: set COSYVOICE_BASE_URL'}"))
    else:
        state, ok = _key_state("DASHSCOPE_API_KEY")
        speech_problems += not ok
        rows.append(("speech synthesis", f"qwen ({tts.voice}, {tts.voice_mode})  [{state}]"))

    root = namespaced_memory_root()
    backend = memory_backend_name()
    rows.append(("session memory", "Milvus @ " + _redact_uri(str(os.environ.get("MILVUS_URI") or "")) if backend == "milvus"
                 else f"local files @ {root / 'chunks'}"))
    objects = load_object_config()
    rows.append(("object memory", "disabled" if not objects.enabled else (
        "Milvus" if objects.backend == "milvus" else f"SQLite @ {root / 'object_memories.sqlite3'}")))
    frames = frame_store_provider()
    rows.append(("memory images", "MongoDB (MONGODB_URI)" if frames == "mongodb"
                 else f"local file @ {root / 'frames.sqlite3'}"))

    if face_identity_enabled():
        service = load_face_identity_service_config()
        rows.append(("face identity", f"enabled, profile {service.profile} @ {_redact_uri(service.url)}"))
    else:
        rows.append(("face identity", "not enabled (set FACE_IDENTITY_PROFILE to use a FaceIdentity service)"))

    # Built-in TaskBrainRunner is used unless TASK_AGENT=pi is set.
    use_pi = str(os.environ.get("TASK_AGENT") or "").strip().lower() == "pi"
    pi_cli = (Path(__file__).resolve().parents[1] / "main_agent" / "brain" / "task" / "pi_agent" / "pi"
              / "packages" / "coding-agent" / "dist" / "bundle" / "cli.js")
    pi_node_env = str(os.environ.get("PI_NODE") or "").strip()
    node = _resolve_executable(pi_node_env) if pi_node_env else shutil.which("node")
    if not use_pi:
        suffix = " (pi CLI also built; set TASK_AGENT=pi to enable)" if pi_cli.is_file() else " (optional: set TASK_AGENT=pi after running setup_pi.py)"
        rows.append(("task brain", f"built-in TaskBrainRunner{suffix}"))
    elif not pi_cli.is_file():
        rows.append(("task brain", "TASK_AGENT=pi, but pi is not built (run main_agent/brain/task/pi_agent/setup_pi.py)"))
    elif not node:
        detail = f"PI_NODE={pi_node_env!r} not executable" if pi_node_env else "node was not found"
        rows.append(("task brain", f"TASK_AGENT=pi, pi is built, but {detail} (install Node.js >= 22.19 or set PI_NODE)"))
    else:
        rows.append(("task brain", f"pi ready, node @ {node}"))

    site_map = load_map()
    if site_map is None:
        rows.append(("map", f"none (disabled or no map.json in {maps_dir()})"))
    else:
        mapping = "transform" if site_map.transform is not None else f"{len(site_map.anchors)} anchors"
        rows.append(("map", f"{site_map.map_id or '(no map_id)'} @ {site_map.directory}  "
                            f"({len(site_map.landmarks)} landmarks, {len(site_map.edges)} edges, {mapping}, "
                            f"image: {site_map.image.name if site_map.image else 'none'})"))

    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        print(f"{label.ljust(width)}  {value}")
    print()
    if problems:
        print("The model has no credentials: set DEEPSEEK_API_KEY in .env (see .env.example).")
        return 1
    if speech_problems:
        print(f"{speech_problems} speech/embedding service(s) have no credentials. The backend starts, but the "
              "agent cannot hear you, speak aloud or search memory by vector until they are set.")
        return 0
    print("Every selected service has credentials. Start the backend with ./venom or venom.cmd.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
