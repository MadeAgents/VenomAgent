# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


_WORKSPACE_PI = Path(__file__).resolve().parent / "workspace" / ".pi"
_PROVIDER = "venom-gateway"
# deepseek-flash in pi's bundled catalog: 1_000_000 context, 384_000 output ceiling.
# The task brain currently caps one decision at 1024 tokens with thinking off.
# 8192 leaves room for one tool call plus a short reasoning block, without letting
# a single turn consume the catalog's 384_000 output ceiling.
_DEEPSEEK_FLASH_CONTEXT_WINDOW = 1_000_000
_DEEPSEEK_FLASH_MAX_TOKENS = 8192
_DEEPSEEK_FLASH_IMAGE_LIMITS = {
    "images": {
        "resize": {
            "maxWidth": 2000,
            "maxHeight": 2000,
            "maxBytes": 4_718_592,
            "jpegQuality": 80,
        }
    }
}


@dataclass(frozen=True)
class PiLlmConfig:
    base_url: str
    api_key: str
    model: str
    context_window: int
    max_tokens: int


@dataclass(frozen=True)
class PiLlmFiles:
    settings_path: Path
    models_path: Path


def resolve_pi_llm_config(env: Mapping[str, str] | None = None) -> PiLlmConfig:
    """Read pi's OpenAI-compatible endpoint from the environment.

    ``PI_*`` wins, then ``DEEPSEEK_*``; the model falls back to the brain model.
    ``deepseek-flash`` uses pi's catalog window and an 8192 output budget
    when the size variables are unset.
    """

    values = os.environ if env is None else env
    model = _optional(values, "PI_MODEL", "DEEPSEEK_MODEL", "BRAIN_VL_MODEL")
    if not model:
        from config import load_brain_config

        model = load_brain_config().vl.model
    return PiLlmConfig(
        base_url=_optional(values, "PI_BASE_URL", "DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
        api_key=_first(values, "PI_API_KEY", "DEEPSEEK_API_KEY"),
        model=model,
        context_window=_sized(values, "PI_CONTEXT_WINDOW", model),
        max_tokens=_sized(values, "PI_MAX_TOKENS", model),
    )


def render_pi_llm_config(
    env: Mapping[str, str] | None = None,
    *,
    output_dir: str | Path | None = None,
) -> PiLlmFiles:
    """Write the files pi reads for one spawned task-brain process.

    Project ``settings.json`` only selects the model and turns off built-in
    tools. The provider block goes to ``models.json``, which pi loads from
    the agent directory rather than from project settings.
    """

    config = resolve_pi_llm_config(env)
    directory = Path(output_dir) if output_dir is not None else _WORKSPACE_PI
    directory.mkdir(parents=True, exist_ok=True)
    settings_path = directory / "settings.json"
    models_path = directory / "models.json"
    model = {
        "id": config.model,
        "contextWindow": config.context_window,
        "maxTokens": config.max_tokens,
        "input": ["text", "image"],
    }
    if config.model == "deepseek-flash":
        model["inputLimits"] = _DEEPSEEK_FLASH_IMAGE_LIMITS
        # Declare reasoning support so pi's openai-completions provider emits
        # thinking={"type":"disabled"} for setThinkingLevel("off"). The map
        # intentionally lacks "off": pi then disables thinking outright, while
        # low/high/max pass through as DeepSeek reasoning_effort.
        model["reasoning"] = True
        model["thinkingLevelMap"] = {"low": "low", "high": "high", "max": "max"}
        model["compat"] = {"supportsReasoningEffort": True}
    _write_json(settings_path, {
        "defaultProvider": _PROVIDER,
        "defaultModel": config.model,
        "defaultTools": [],
        # pi still decides *when the token window is full*. keepRecentTokens is
        # only low enough that a task-brain turn/image compact can run; the
        # extension replaces the cut and the coding-agent summary.
        "compaction": {
            "enabled": True,
            "reserveTokens": 16384,
            "keepRecentTokens": 1,
        },
    })
    _write_json(models_path, {
        "providers": {
            _PROVIDER: {
                "baseUrl": config.base_url,
                "api": "openai-completions",
                "apiKey": config.api_key,
                "models": [model],
            }
        }
    })
    return PiLlmFiles(settings_path=settings_path, models_path=models_path)


def _optional(values: Mapping[str, str], *names: str) -> str:
    for name in names:
        raw = str(values.get(name) or "").strip()
        if raw:
            return raw
    return ""


def _first(values: Mapping[str, str], *names: str) -> str:
    for name in names:
        raw = str(values.get(name) or "").strip()
        if raw:
            return raw
    raise ValueError("Missing required environment variable: " + " or ".join(names))


def _sized(values: Mapping[str, str], name: str, model: str) -> int:
    raw = str(values.get(name) or "").strip()
    if raw:
        return _positive_int(name, raw)
    if model == "deepseek-flash":
        if name == "PI_CONTEXT_WINDOW":
            return _DEEPSEEK_FLASH_CONTEXT_WINDOW
        if name == "PI_MAX_TOKENS":
            return _DEEPSEEK_FLASH_MAX_TOKENS
    raise ValueError(f"Missing required environment variable: {name}")


def _positive_int(name: str, raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
