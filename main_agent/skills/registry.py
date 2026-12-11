# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable
from threading import RLock

from .contracts import SkillScope, SkillSpec


class SkillRegistry:
    """Versioned, copy-on-write catalog for built-in and device skills."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._skills: dict[str, SkillSpec] = {}
        self._revision = 0

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def register(self, spec: SkillSpec) -> None:
        with self._lock:
            if spec.name in self._skills:
                raise ValueError(f"Skill already registered: {spec.name}")
            updated = dict(self._skills)
            updated[spec.name] = spec
            self._skills = updated
            self._revision += 1

    def register_many(self, specs: Iterable[SkillSpec]) -> None:
        values = tuple(specs)
        with self._lock:
            updated = dict(self._skills)
            for spec in values:
                if spec.name in updated:
                    raise ValueError(f"Skill already registered: {spec.name}")
                updated[spec.name] = spec
            if values:
                self._skills = updated
                self._revision += 1

    def resolve(self, scope: SkillScope, name: str) -> SkillSpec | None:
        with self._lock:
            spec = self._skills.get(str(name or "").strip())
            return spec if spec is not None and scope in spec.scopes else None

    def specs_for(self, scope: SkillScope) -> tuple[SkillSpec, ...]:
        with self._lock:
            return tuple(
                spec for spec in self._skills.values() if scope in spec.scopes
            )

    def search(
        self,
        scope: SkillScope,
        query: str,
        *,
        limit: int = 10,
    ) -> tuple[SkillSpec, ...]:
        terms = tuple(part.casefold() for part in str(query or "").split() if part)
        candidates = self.specs_for(scope)
        if not terms:
            return candidates[:max(1, limit)]
        ranked = []
        for spec in candidates:
            text = f"{spec.name} {spec.description}".casefold()
            score = sum(term in text for term in terms)
            if score:
                ranked.append((score, spec.name, spec))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in ranked[:max(1, limit)])

    def unregister_provider(self, provider_id: str) -> tuple[str, ...]:
        provider = str(provider_id or "").strip()
        with self._lock:
            removed = tuple(
                name for name, spec in self._skills.items()
                if spec.provider_id == provider
            )
            if not removed:
                return ()
            self._skills = {
                name: spec for name, spec in self._skills.items()
                if name not in removed
            }
            self._revision += 1
            return removed

