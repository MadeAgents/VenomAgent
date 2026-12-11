# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Shared YAML and Jinja loader for every MainAgent prompt family."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader, Template


PROMPTS_DIR = Path(__file__).parent


class PromptManager:
    """Resolve template references once and render text or structured sections."""

    def __init__(self, prompts_dir: str | Path | None = None) -> None:
        self._prompts_dir = Path(prompts_dir) if prompts_dir is not None else PROMPTS_DIR
        self._env = Environment(
            loader=FileSystemLoader(str(self._prompts_dir)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._cache: dict[str, dict[str, Any]] = {}
        self._templates: dict[str, Template] = {}

    @classmethod
    def get_instance(cls) -> PromptManager:
        return get_prompt_manager()

    def load(self, name: str, file: str) -> dict[str, Any]:
        cache_key = f"{file}:{name}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        path = self._prompts_dir / file
        if not path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        definition = data.get(name)
        if not definition:
            raise KeyError(f"Prompt '{name}' not found in {path}")
        if "source" in definition:
            source = self.load(definition.get("source_name", name), definition["source"])
            for key in definition.get("source_section", ()):
                source = source[key]
            definition = source
        self._cache[cache_key] = definition
        return definition

    def render(self, name: str, file: str, **variables: Any) -> dict[str, Any]:
        result = {
            key: str(value) if key == "version" else self._render_value(value, variables)
            for key, value in self.load(name, file).items()
        }
        if not result.get("system") and result.get("instruction"):
            result["system"] = result["instruction"]
        if result.get("system"):
            result["instruction"] = result["system"]
        return result

    def render_section(
        self, name: str, section: str | tuple[str, ...], file: str, **variables: Any,
    ) -> Any:
        """Keep dictionaries and lists structured; dotted strings select nested keys."""
        value: Any = self.load(name, file)
        keys = section.split(".") if isinstance(section, str) else section
        for key in keys:
            value = value[key]
        return self._render_value(value, variables)

    def render_text(
        self, name: str, section: str | tuple[str, ...], file: str, **variables: Any,
    ) -> str:
        """Render native brain messages with their existing trailing-newline policy."""
        return str(self.render_section(name, section, file, **variables)).rstrip("\n")

    def version(self, name: str, *, file: str) -> str:
        return str(self.load(name, file).get("version") or "")

    def get_system_prompt(self, name: str, file: str, **variables: Any) -> str:
        return str(self.render(name, file, **variables).get("system") or "")

    def get_user_prompt(self, name: str, file: str, **variables: Any) -> Any:
        return self.render(name, file, **variables).get("user", "")

    def _render_value(self, value: Any, variables: dict[str, Any]) -> Any:
        if isinstance(value, str):
            template = self._templates.get(value)
            if template is None:
                template = self._env.from_string(value)
                self._templates[value] = template
            return template.render(**variables)
        if isinstance(value, dict):
            return {key: self._render_value(item, variables) for key, item in value.items()}
        if isinstance(value, list):
            return [self._render_value(item, variables) for item in value]
        return value


_manager: PromptManager | None = None


def get_prompt_manager() -> PromptManager:
    global _manager
    if _manager is None:
        _manager = PromptManager()
    return _manager
