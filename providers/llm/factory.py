# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Create model clients. Every chat/vision call of every role goes to DeepSeek.

Credentials: ``DEEPSEEK_API_KEY``. ``DEEPSEEK_BASE_URL`` may point at another
DeepSeek-compatible endpoint. The model name of each role comes from the
project YAML (``brain.vl.model``, ``memory.llm.model``) or ``BRAIN_VL_MODEL`` /
``MEMORY_MODEL`` / ``VISUAL_MODEL``. Embeddings are a separate service
(``memory.embedding``) because DeepSeek does not provide one.
"""

import os
from collections.abc import Mapping

from config import (
    EmbeddingConfig,
    LLMRoleConfig,
    load_brain_config,
    load_memory_runtime_config,
)
from providers.llm.base import BaseEmbeddingClient, BaseLLMClient
from providers.llm.deepseek import DEEPSEEK_BASE_URL, DeepSeekClient

LLM_PROVIDER = "deepseek"


def create_brain_client_from_env(
    env: Mapping[str, str] | None = None,
    *,
    allow_missing: bool = False,
    model_type: str = "vl",
    config: LLMRoleConfig | None = None,
) -> BaseLLMClient | None:
    """Client for the interaction, task, visual and todo brains."""
    del model_type  # one vision-language role; kept for callers that still pass it
    role = config or load_brain_config().vl
    return _deepseek_client(role, _env_values(env), allow_missing)


def create_visual_client_from_env(
    env: Mapping[str, str] | None = None,
) -> BaseLLMClient | None:
    """Independent client object for visual skills; same service, optional ``VISUAL_MODEL``."""
    values = _env_values(env)
    role = load_brain_config().vl
    model = str(values.get("VISUAL_MODEL") or "").strip()
    if model:
        role = role.model_copy(update={"model": model})
    return _deepseek_client(role, values, allow_missing=False)


def create_memory_client_from_env(
    env: Mapping[str, str] | None = None,
    *,
    allow_missing: bool = False,
    config: LLMRoleConfig | None = None,
) -> BaseLLMClient | None:
    """Client for summaries, fact consolidation and object memory."""
    role = config or load_memory_runtime_config().llm
    return _deepseek_client(role, _env_values(env), allow_missing)


def create_llm_client_from_env(
    env: Mapping[str, str] | None = None,
    *,
    allow_missing: bool = False,
    **_legacy: object,
) -> BaseLLMClient | None:
    """Compatibility entry point: the brain client."""
    return create_brain_client_from_env(env, allow_missing=allow_missing)


def create_gate_client_from_env(
    env: Mapping[str, str] | None = None,
    *,
    fallback: BaseLLMClient | None = None,
) -> BaseLLMClient | None:
    """The interaction input gate shares the brain client."""
    del env
    return fallback


def create_embedding_client_from_env(
    env: Mapping[str, str] | None = None,
    *,
    allow_missing: bool = False,
    config: EmbeddingConfig | None = None,
) -> BaseEmbeddingClient | None:
    values = _env_values(env)
    embedding_config = config or load_memory_runtime_config().embedding
    provider_name = embedding_config.provider.lower()
    embedding_model = embedding_config.model

    if provider_name in {"openai", "openai-compatible"}:
        api_key = str(values.get("EMBEDDING_API_KEY") or "").strip()
        base_url = str(values.get("EMBEDDING_BASE_URL") or "").strip()
        if not api_key:
            return _missing_or_raise("EMBEDDING_API_KEY", allow_missing)
        if not base_url:
            return _missing_or_raise("EMBEDDING_BASE_URL", allow_missing)
        return BaseEmbeddingClient(
            api_key=api_key,
            model=embedding_model,
            base_url=base_url,
            provider_name="openai",
        )

    if provider_name == "dashscope":
        from providers.llm.dashscope_embedding import DashScopeEmbeddingClient

        api_key = (
            str(values.get("EMBEDDING_DASHSCOPE_API_KEY") or "").strip()
            or str(values.get("DASHSCOPE_API_KEY") or "").strip()
        )
        if not api_key:
            return _missing_or_raise(
                "EMBEDDING_DASHSCOPE_API_KEY or DASHSCOPE_API_KEY",
                allow_missing,
            )
        return DashScopeEmbeddingClient(api_key=api_key, model=embedding_model)

    raise ValueError(f"Unsupported embedding provider: {provider_name}")


def _deepseek_client(
    role: LLMRoleConfig,
    values: Mapping[str, str],
    allow_missing: bool,
) -> BaseLLMClient | None:
    provider = str(role.provider or "").strip().lower()
    if provider != LLM_PROVIDER:
        raise ValueError(
            f"Unsupported LLM provider: {provider or '<empty>'}. All model calls use {LLM_PROVIDER}."
        )
    api_key = str(values.get("DEEPSEEK_API_KEY") or "").strip()
    if not api_key:
        return _missing_or_raise("DEEPSEEK_API_KEY", allow_missing)
    base_url = str(values.get("DEEPSEEK_BASE_URL") or "").strip() or DEEPSEEK_BASE_URL
    return DeepSeekClient(api_key=api_key, model=role.model, base_url=base_url)


def _missing_or_raise(name: str, allow_missing: bool) -> None:
    if allow_missing:
        return None
    raise ValueError(f"Missing required environment variable: {name}")


def _env_values(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env
