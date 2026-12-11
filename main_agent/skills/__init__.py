# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

from config import resolve_embodiment_identity

from .contracts import SkillScope, SkillSpec
from .loader import load_skill_directory
from .registry import SkillRegistry
from .runtime import render_skill_catalog
from .tools import skill_tools

_AGENTS = (
    Path(__file__).resolve().parents[1]
    / "brain" / "task" / "pi_agent" / "workspace" / ".agents"
)


def skill_source_dirs(embodiment: str | None = None) -> tuple[Path, ...]:
    """Common skills, plus the folder for one embodiment.

    Pi only scans ``.agents/skills``. Embodiment manuals live beside that
    directory, so another body never appears in the scanned tree.
    """

    identity = resolve_embodiment_identity(override=embodiment)
    dirs = [_AGENTS / "skills"]
    if identity and identity == Path(identity).name and identity not in {".", ".."}:
        extra = _AGENTS / "embodiment" / identity
        if extra.is_dir():
            dirs.append(extra)
    return tuple(dirs)


def builtin_skills(embodiment: str | None = None) -> tuple[SkillSpec, ...]:
    """Load the skill set shared with the pi task brain."""

    specs: list[SkillSpec] = list(load_skill_directory(Path(__file__).parent / "builtins"))
    for source in skill_source_dirs(embodiment):
        specs.extend(load_skill_directory(source))
    return tuple(specs)


def install_workspace_skills(workspace: Path, embodiment: str | None = None) -> None:
    """Copy the visible skill set into a pi workspace.

    The package tree stays the source. A resident workspace only receives the
    common manuals and the current embodiment's manuals.
    """

    dest = workspace / ".agents" / "skills"
    sources = skill_source_dirs(embodiment)
    if any(dest.resolve() == source.resolve() for source in sources):
        return
    dest.mkdir(parents=True, exist_ok=True)
    for child in dest.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    for source in sources:
        if not source.is_dir():
            continue
        for child in source.iterdir():
            if child.is_dir():
                shutil.copytree(child, dest / child.name)


__all__ = [
    "SkillRegistry",
    "SkillScope",
    "SkillSpec",
    "builtin_skills",
    "install_workspace_skills",
    "render_skill_catalog",
    "skill_source_dirs",
    "skill_tools",
]
