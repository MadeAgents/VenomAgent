# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from http import HTTPStatus
from typing import Any

from providers.llm.base import LLMProviderError
from providers.llm.schemas import EmbeddingResponse


class DashScopeEmbeddingClient:
    """Memory embeddings via DashScope native ``TextEmbedding.call``."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "qwen3.7-text-embedding-flash",
    ) -> None:
        key = str(api_key or "").strip()
        if not key:
            raise ValueError("api_key is required")
        self._api_key = key
        self._model = model
        self._provider_name = "dashscope-embedding"

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model(self) -> str:
        return self._model

    async def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
    ) -> EmbeddingResponse:
        embedding_model = model or self._model
        payload = [str(item) for item in texts]
        try:
            response = await asyncio.to_thread(
                self._call_sync, embedding_model, payload
            )
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"{self._provider_name} embedding API error: {exc}"
            ) from exc
        return response

    def _call_sync(self, embedding_model: str, texts: list[str]) -> EmbeddingResponse:
        import dashscope

        dashscope.api_key = self._api_key
        resp = dashscope.TextEmbedding.call(model=embedding_model, input=texts)
        status = _dashscope_get(resp, "status_code")
        if status != HTTPStatus.OK:
            raise LLMProviderError(
                f"{self._provider_name} embedding failed: "
                f"status={status} code={_dashscope_get(resp, 'code')} "
                f"message={_dashscope_get(resp, 'message') or resp}"
            )
        vectors = _embeddings_from_output(_dashscope_get(resp, "output"))
        if len(vectors) != len(texts):
            raise LLMProviderError(
                f"{self._provider_name} embedding count mismatch: "
                f"got {len(vectors)} expected {len(texts)}"
            )
        usage = _dashscope_get(resp, "usage") or {}
        if not isinstance(usage, dict):
            usage = {
                "prompt_tokens": _dashscope_get(usage, "input_tokens")
                or _dashscope_get(usage, "total_tokens")
                or 0,
                "total_tokens": _dashscope_get(usage, "total_tokens") or 0,
            }
        return EmbeddingResponse(
            embeddings=vectors,
            model=str(_dashscope_get(resp, "model") or embedding_model),
            provider=self._provider_name,
            raw={"response": resp},
            usage=usage if isinstance(usage, dict) else {},
        )


def _dashscope_get(resp: Any, key: str) -> Any:
    if resp is None:
        return None
    if isinstance(resp, dict):
        return resp.get(key)
    try:
        return resp[key]
    except Exception:
        return None


def _embeddings_from_output(output: Any) -> list[list[float]]:
    if output is None:
        return []
    rows = None
    if isinstance(output, dict):
        rows = output.get("embeddings")
    else:
        rows = _dashscope_get(output, "embeddings")
    if not rows:
        return []
    indexed: list[tuple[int, list[float]]] = []
    for index, item in enumerate(rows):
        if isinstance(item, dict):
            vector = item.get("embedding") or []
            text_index = int(item.get("text_index", index))
        else:
            vector = _dashscope_get(item, "embedding") or []
            text_index = int(_dashscope_get(item, "text_index") or index)
        indexed.append((text_index, [float(value) for value in vector]))
    indexed.sort(key=lambda pair: pair[0])
    return [vector for _, vector in indexed]
