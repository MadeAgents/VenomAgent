# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import yaml

from .contracts import SkillSpec


def load_skill_directory(root: str | Path, *, provider_id: str = "builtin") -> tuple[SkillSpec, ...]:
    base = Path(root)
    specs: list[SkillSpec] = []
    if not base.is_dir():
        return ()
    seen: set[Path] = set()
    for metadata_path in sorted(base.glob("*/skill.yaml")):
        data = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        instructions_path = metadata_path.with_name("SKILL.md")
        if not instructions_path.is_file():
            raise FileNotFoundError(f"Skill instructions not found: {instructions_path}")
        specs.append(_spec_from_mapping(
            data,
            instructions_path.read_text(encoding="utf-8").strip(),
            provider_id=provider_id,
        ))
        seen.add(metadata_path.parent)
    for instructions_path in sorted(base.glob("*/SKILL.md")):
        if instructions_path.parent in seen:
            continue
        specs.append(_spec_from_markdown(instructions_path, provider_id=provider_id))
    return tuple(specs)


def _spec_from_markdown(path: Path, *, provider_id: str) -> SkillSpec:
    text = path.read_text(encoding="utf-8").strip()
    if not text.startswith("---"):
        raise ValueError(f"Skill frontmatter is required: {path}")
    end = text.find("\n---", 3)
    if end < 0:
        raise ValueError(f"Skill frontmatter is not closed: {path}")
    data = yaml.safe_load(text[3:end]) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Skill frontmatter must be a mapping: {path}")
    return _spec_from_mapping(data, text[end + 4:].strip(), provider_id=provider_id)


def _spec_from_mapping(data: dict, instructions: str, *, provider_id: str) -> SkillSpec:
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    name = str(metadata.get("venom_name") or data.get("name") or "").strip()
    if name and ":" not in name:
        name = "builtin:" + name.replace("-", "_")
    scopes = data.get("scopes") or ("task",)
    return SkillSpec(
        name=name,
        description=str(data.get("description") or "").strip(),
        instructions=instructions,
        scopes=frozenset(str(item) for item in scopes),  # type: ignore[arg-type]
        version=str(data.get("version") or metadata.get("version") or "1"),
        provider_id=provider_id,
    )

