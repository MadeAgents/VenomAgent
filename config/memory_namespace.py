# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Machine-local memory identity, independent of a shareable dotenv file."""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from uuid import uuid4

from dotenv.parser import parse_stream


MEMORY_NAMESPACE_ENV = "MEMORY_NAMESPACE"
_VALID_NAMESPACE = re.compile(r"[a-z0-9][a-z0-9_]{0,63}")
_local_env_path = Path(__file__).resolve().parents[1] / ".env.local"
# Distinguish our previous resolution from an explicit process override when
# backend and monitor startup code loads dotenv more than once.
_loaded_namespace: str | None = None


def validate_namespace(value: str) -> str:
    value = value.strip()
    if not _VALID_NAMESPACE.fullmatch(value):
        raise ValueError("MEMORY_NAMESPACE must be 1-64 lowercase letters, digits or underscores, "
                         "starting with a letter or digit")
    return value


def namespace_path() -> Path:
    return Path.home() / ".venom" / "memory_namespace"


def automatic_namespace(path: Path | None = None) -> str:
    """Publish one complete ID atomically, even when two services start together."""
    path = path if path is not None else namespace_path()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        candidate = "device_" + uuid4().hex
        # An exclusive hard link publishes a fully written file without replacing
        # another process's winner. A corrupt/unreadable file must never cause an
        # unnoticed identity change or a fallback to somebody else's namespace.
        fd, temporary = tempfile.mkstemp(prefix=".namespace-", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(candidate + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            Path(temporary).unlink(missing_ok=True)
    try:
        return validate_namespace(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid saved memory namespace in {path}; repair it explicitly") from exc


def _local_namespace() -> str:
    # No interpolation: a local manual identity must be a literal stable name.
    if not _local_env_path.exists():
        return ""
    with _local_env_path.open(encoding="utf-8") as stream:
        bindings = list(parse_stream(stream))
    if any(binding.error for binding in bindings):
        raise ValueError(f"Invalid local namespace configuration in {_local_env_path}")
    values = {binding.key: binding.value for binding in bindings if binding.key is not None}
    return str(values.get(MEMORY_NAMESPACE_ENV) or "").strip()


def memory_namespace() -> str:
    explicit = str(os.environ.get(MEMORY_NAMESPACE_ENV) or "").strip()
    selected = explicit or _local_namespace()
    return validate_namespace(selected) if selected else automatic_namespace()


def configure_namespace(env_path: Path) -> str:
    """Resolve local/process overrides before interpolating the shared dotenv."""
    global _local_env_path, _loaded_namespace
    _local_env_path = env_path.with_name(env_path.name + ".local")
    explicit = str(os.environ.get(MEMORY_NAMESPACE_ENV) or "").strip()
    if explicit == _loaded_namespace:
        explicit = ""
    selected = explicit or _local_namespace()
    resolved = validate_namespace(selected) if selected else automatic_namespace()
    os.environ[MEMORY_NAMESPACE_ENV] = resolved
    # Preserve explicit process overrides across repeated loads as well.
    if not explicit:
        _loaded_namespace = resolved
    return resolved
