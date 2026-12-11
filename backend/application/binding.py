# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Backend-only session bindings shared by input, output and tool assembly."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from config import load_project_config, load_control_config
from config.connection_defaults import resource_family
from .device_capabilities import media_capabilities

ROLES = ("input.image", "input.audio", "input.text", "output.audio")


@dataclass(frozen=True)
class RoleBinding:
    device_id: str = ""
    resource_id: str = ""
    family: str = ""
    status: str = "unavailable"
    source: str = "auto(claim)"


class SessionBindingTable:
    def __init__(self, registry: Any, *, identity_provider: Callable[[], str],
                 selector_provider: Callable[[str | None], str], session_id: str = "default",
                 emit: Callable[[str, dict[str, Any]], None] | None = None) -> None:
        self.registry = registry
        self.session_id = session_id
        self._identity_provider = identity_provider
        self._selector_provider = selector_provider
        self._emit = emit or (lambda *_: None)
        self._resolved: dict[str, RoleBinding] = {}
        self._revision = 0
        self._conflicts: list[dict[str, Any]] = []
        self._sessions: dict[str, SessionBindingTable] = {}
        registry.subscribe(self.refresh)
        self.refresh()

    def for_session(self, session_id: str = "default") -> SessionBindingTable:
        if session_id == self.session_id:
            return self
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionBindingTable(
                self.registry, identity_provider=self._identity_provider,
                selector_provider=self._selector_provider, session_id=session_id, emit=self._emit)
        return self._sessions[session_id]

    @property
    def revision(self) -> int:
        return self._revision

    def prune_sessions(self) -> None:
        active = {sid for connection in self.registry._media.values() for sid in connection.sessions}
        for sid in set(self._sessions) - active:
            table = self._sessions.pop(sid)
            self.registry.unsubscribe(table.refresh)

    def refresh(self) -> None:
        identity = self._identity_provider()
        configured = {key.replace("perception.", "input."): resource_family(value)
                      for key, value in media_capabilities(identity).items()}
        explicit = (load_project_config().get("embodiment") or {}).get("capabilities") or {}
        explicit = {key.replace("perception.", "input."): resource_family(value)
                    for key, value in explicit.items()}
        selector = self._selector_provider(identity)
        # A deployment profile is not a physical-device selector.
        selected = str(os.environ.get("VENOM_DEVICE_ID") or (selector if selector != identity else ""))
        resolved = {}
        conflicts = []
        send_to_robot = load_control_config().tts.send_to_robot
        for role in ROLES:
            previous = self._resolved.get(role, RoleBinding())
            candidates = self.registry.candidates(role, self.session_id) if role in configured else []
            if role == "output.audio" and not send_to_robot:
                candidates = [record for record in candidates if record.resources[role].family != "robot"]

            def priority(record):
                resource = record.resources[role]
                implicit = all(c.implicit for c in record.media.values())
                return (record.device_id != selected if selected else False,
                        resource.family != explicit[role] if role in explicit else False,
                        implicit, resource.family != configured.get(role),
                        record.moves_body() if role.startswith("input.") else False)

            if not candidates:
                resolved[role] = RoleBinding(previous.device_id, previous.resource_id, previous.family,
                                             "degraded" if previous.device_id else "unavailable", previous.source)
                continue
            rank = min(priority(record) for record in candidates)
            finalists = [record for record in candidates if priority(record) == rank]
            winner = next((record for record in finalists if record.device_id == previous.device_id), finalists[0])
            resource = winner.resources[role]
            source = "auto(config)" if winner.device_id == selected or role in explicit else "auto(claim)"
            resolved[role] = RoleBinding(winner.device_id, resource.resource_id, resource.family, "active", source)
            if len(finalists) > 1:
                conflicts.append({"role": role, "winner": winner.device_id,
                                  "candidates": [record.device_id for record in finalists]})
        changed = resolved != self._resolved
        if changed:
            self._revision += 1
        self._resolved = resolved
        if conflicts != self._conflicts:
            for conflict in conflicts:
                self._emit("binding_conflict", {"session_id": self.session_id,
                                                "revision": self._revision, **conflict})
        self._conflicts = conflicts
        if changed:
            self._emit("binding_changed", self.snapshot())

    def binding(self, role: str) -> RoleBinding:
        return self._resolved.get(role.replace("perception.", "input."), RoleBinding())

    def admits_input(self, client_id: str, kind: str, resource_id: str = "", *,
                     session_id: str = "default", count_drop: bool = True) -> bool:
        table = self.for_session(session_id)
        connection = self.registry.media_connection(client_id)
        role = f"input.{kind.replace('video', 'image')}"
        bound = table.binding(role)
        aliases = {"mic": {"mic", "microphone"}, "text": {"text", "text_input"}}
        resource_matches = not resource_id or resource_id in aliases.get(bound.resource_id, {bound.resource_id})
        allowed = bool(connection and bound.status == "active" and connection.device_id == bound.device_id
                       and resource_matches)
        if not allowed and count_drop:
            self.registry.record_media_drop(client_id, kind)
        if allowed:
            import time
            self.registry._devices[connection.device_id].last_seen_ms = int(time.time() * 1000)
        return allowed

    def is_output_primary(self, client_id: str, *, session_id: str = "default") -> bool:
        connection = self.registry.media_connection(client_id)
        bound = self.for_session(session_id).binding("output.audio")
        return bool(connection and bound.status == "active" and connection.device_id == bound.device_id)

    def has_registered_devices(self) -> bool:
        return self.registry.media_connected

    def input_source(self, client_id: str, kind: str, *, session_id: str = "default") -> dict[str, Any]:
        table = self.for_session(session_id)
        bound = table.binding(f"input.{kind}")
        return {"device_id": bound.device_id, "resource_id": bound.resource_id,
                "role": f"input.{kind}", "binding_revision": table.revision}

    def preferred_devices(self, spec=None) -> list[str]:
        roles = list(ROLES)
        resource = str(getattr(spec, "resource_id", "") or getattr(spec, "affects_resource_id", ""))
        if getattr(spec, "moves_body", False):
            roles = ["output.audio", *roles]
        elif resource:
            roles.sort(key=lambda role: self.binding(role).resource_id != resource)
        preferred = []
        for role in roles:
            bound = self.binding(role)
            if bound.status != "active":
                continue
            preferred.append(bound.device_id)
            record = self.registry._devices.get(bound.device_id)
            if record:
                for connection in record.media.values():
                    preferred.append(self.registry.control_device_id_for(connection.client_id))
        return list(dict.fromkeys(preferred))

    def snapshot(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "revision": self._revision,
                "bindings": {role: binding.__dict__.copy() for role, binding in self._resolved.items()},
                "conflicts": list(self._conflicts)}


from config import embodiment_id, selected_device_id
from .device_registry import device_registry

device_bindings = SessionBindingTable(device_registry, identity_provider=embodiment_id,
                                     selector_provider=selected_device_id)


def _catalog_digest() -> str:
    from .device_binding import catalog_digest
    return catalog_digest(device_registry, device_bindings)


device_registry.set_catalog_provider(_catalog_digest)
