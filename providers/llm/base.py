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

import asyncio
import logging
import os
from collections import OrderedDict
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Sequence

import httpx
from openai import AsyncOpenAI

from providers.llm.schemas import EmbeddingResponse, LLMMessage, LLMResponse, LLMStreamEvent, ToolCallDelta

logger = logging.getLogger(__name__)

# Upper bound for the client-side uuid->media registry: every frame the
# brains embed lands here once, so without a bound the base64 payloads grow
# the process forever. Evicted uuids also leave the cached set, so the next
# request simply re-sends the full media.
MEDIA_CACHE_LIMIT = 128


class LLMProviderError(RuntimeError):
    pass


class BaseLLMClient:
    supports_tool_streaming = False

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        provider_name: str = "openai",
        timeout_sec: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=httpx.Timeout(timeout_sec),
            max_retries=0,  # we handle retries ourselves
        )
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self._provider_name = provider_name
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries
        self._mm_cached_uuids: set[str] = set()
        self._mm_media_by_uuid: OrderedDict[str, Any] = OrderedDict()
        self._vllm_uuid_media_cache_enabled = _vllm_uuid_media_cache_enabled(
            provider_name=provider_name,
            base_url=base_url,
        )

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model(self) -> str:
        return self._model

    async def aclose(self) -> None:
        """Release the owned HTTP pool and cached media after a session ends."""
        self._mm_cached_uuids.clear()
        self._mm_media_by_uuid.clear()
        await self._client.close()

    async def _retry_api_call(
        self,
        factory: Callable[[], Awaitable[Any]],
        name: str = "API call",
    ) -> Any:
        """Call factory() with retry and exponential backoff."""
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                return await factory()
            except Exception as exc:
                last_exc = exc
                if _is_non_retryable_client_error(exc):
                    raise LLMProviderError(
                        f"{self._provider_name} {name} failed with non-retryable error: {exc}"
                    ) from exc
                if attempt < self._max_retries - 1:
                    wait = min(1.0 * (2 ** attempt), 10.0)
                    logger.warning(
                        "%s %s attempt %d/%d failed: %s — retrying in %.1fs",
                        self._provider_name, name, attempt + 1, self._max_retries, exc, wait,
                    )
                    await asyncio.sleep(wait)
        raise LLMProviderError(
            f"{self._provider_name} {name} failed after {self._max_retries} retries: {last_exc}"
        ) from last_exc

    async def chat(
        self,
        messages: Sequence[LLMMessage | Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError("Subclass must implement chat()")

    async def complete(
        self,
        messages: Sequence[LLMMessage | Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError("Subclass must implement complete()")

    async def chat_stream(
        self,
        messages: Sequence[LLMMessage | Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError("Subclass must implement chat_stream()")

    async def stream_events(
        self,
        messages: Sequence[LLMMessage | Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
        tools: Sequence[dict] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Stream native tool deltas; retry only before publishing any content.

        A role-only opening frame does not commit an attempt. Once text,
        reasoning or tool parameters have escaped, restarting would replay
        speech or tool intent, so a broken stream is surfaced to the caller.
        """
        if not self.supports_tool_streaming:
            raise NotImplementedError(f"{self.provider_name} does not support tool streaming")
        published = False
        attempts = max(1, self._max_retries)
        for attempt in range(1, attempts + 1):
            stream = None
            try:
                payload = self._build_payload(
                    messages, temperature, max_tokens, thinking, reasoning_effort,
                    tools, tool_choice, extra, stream=True,
                )
                payload["stream_options"] = {"include_usage": True, **payload.get("stream_options", {})}
                payload, full_payload, referenced, full_sent = self._prepare_vllm_uuid_media_cache_payload(payload)
                try:
                    stream = await asyncio.wait_for(
                        self._client.chat.completions.create(**payload), self._timeout_sec,
                    )
                except Exception as exc:
                    if not referenced or not self._is_vllm_uuid_cache_miss(exc):
                        raise
                    self._forget_vllm_media_cached(referenced)
                    stream = await asyncio.wait_for(
                        self._client.chat.completions.create(**full_payload), self._timeout_sec,
                    )
                    self._mark_vllm_media_cached(referenced | full_sent)
                else:
                    self._mark_vllm_media_cached(full_sent)
                iterator = stream.__aiter__()
                while True:
                    try:
                        chunk = await asyncio.wait_for(iterator.__anext__(), self._timeout_sec)
                    except StopAsyncIteration:
                        break
                    choice = chunk.choices[0] if chunk.choices else None
                    delta = choice.delta if choice else None
                    calls = tuple(
                        ToolCallDelta(
                            index=tc.index,
                            id=tc.id or "",
                            name=(tc.function.name or "") if tc.function else "",
                            arguments=(tc.function.arguments or "") if tc.function else "",
                        )
                        for tc in (getattr(delta, "tool_calls", None) or ())
                    )
                    event = LLMStreamEvent(
                        text=getattr(delta, "content", None) or "",
                        reasoning=getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or "",
                        tool_calls=calls,
                        finish_reason=(choice.finish_reason or "") if choice else "",
                        usage=_usage(getattr(chunk, "usage", None)),
                        model=getattr(chunk, "model", None) or self.model,
                        attempt=attempt,
                    )
                    if event.text or event.reasoning or calls:
                        published = True
                    yield event
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if published or _is_non_retryable_client_error(exc) or attempt == attempts:
                    error = LLMProviderError(
                        f"{self.provider_name} stream failed on attempt {attempt}: {type(exc).__name__}: {exc}"
                    )
                    error.attempts = attempt
                    error.partial = published
                    raise error from exc
                logger.warning("%s stream attempt %d/%d failed: %s", self.provider_name, attempt, attempts, type(exc).__name__)
                yield LLMStreamEvent(event_type="retry", attempt=attempt + 1)
                await asyncio.sleep(min(2 ** (attempt - 1), 10))
            finally:
                if stream is not None:
                    try:
                        await stream.close()
                    except Exception:
                        logger.debug("stream close failed", exc_info=True)

    def _parse_responses_response(self, response: Any) -> LLMResponse:
        """Parse a responses-API style non-stream response."""
        text = ""
        reasoning = None

        outputs = getattr(response, "output", None) or []
        for output in outputs:
            output_type = getattr(output, "type", None)
            if output_type == "message" and hasattr(output, "content"):
                for item in output.content:
                    item_type = getattr(item, "type", None)
                    if item_type in ("output_text", "text"):
                        text = getattr(item, "text", "") or ""
            elif output_type == "reasoning":
                summary = getattr(output, "summary", None)
                if summary:
                    reasoning = "\n".join(s.text for s in summary if hasattr(s, "text"))

        return LLMResponse(
            text=text,
            model=str(getattr(response, "model", None) or self._model),
            provider=self._provider_name,
            raw={"response": response},
            usage=_usage(getattr(response, "usage", None)),
            reasoning_content=reasoning or "",
        )

    def _parse_responses_stream_response(self, chunks: list[Any]) -> LLMResponse:
        """Parse a responses-API style stream response."""
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict = {}
        model = self._model

        for chunk in chunks:
            chunk_model = getattr(chunk, "model", None)
            if chunk_model:
                model = str(chunk_model)
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage:
                usage = _usage(chunk_usage)
            for output in getattr(chunk, "output", []) or []:
                if output.type == "message" and output.content:
                    for item in output.content:
                        if item.type in ("output_text", "text") and item.text:
                            text_parts.append(item.text)
                elif output.type == "reasoning":
                    summary = getattr(output, "summary", None)
                    if summary:
                        reasoning_parts.append("\n".join(s.text for s in summary if hasattr(s, "text")))

        return LLMResponse(
            text="".join(text_parts),
            model=model,
            provider=self._provider_name,
            raw={"chunks": chunks},
            usage=usage,
            reasoning_content="".join(reasoning_parts),
        )

    def _prepare_vllm_uuid_media_cache_payload(
        self,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], set[str], set[str]]:
        """Replace cached image payloads with uuid-only references for vLLM.

        Returns ``(optimized_payload, full_payload, referenced, full_sent)``.
        ``referenced`` are uuids sent without media data; ``full_sent`` are
        uuids whose full media data is included and should be marked cached if
        the request succeeds.

        The incoming payload is freshly built per call and owned here, so the
        optimized form is produced in place. The full variant is rebuilt
        constructively — shallow copies around immutable string leaves —
        instead of deep-copying megabytes of base64 twice per request.
        """

        if not self._vllm_uuid_media_cache_enabled:
            resolved_payload = _resolve_private_media_fallbacks(payload)
            return resolved_payload, resolved_payload, set(), set()

        referenced: set[str] = set()
        full_sent: set[str] = set()
        optimized_messages = list(payload.get("messages") or [])
        full_messages = list(optimized_messages)
        for index, message in enumerate(optimized_messages):
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            if not any(isinstance(item, dict) and item.get("uuid") for item in content):
                continue
            full_content = list(content)
            full_messages[index] = {**message, "content": full_content}
            for item_index, item in enumerate(content):
                if not isinstance(item, dict) or not item.get("uuid"):
                    continue
                full_item = dict(item)
                if isinstance(full_item.get("image_url"), dict):
                    # Break the nested-dict share: the optimized item below
                    # mutates its own image_url in place.
                    full_item["image_url"] = dict(full_item["image_url"])
                full_content[item_index] = full_item
                self._prepare_media_pair(item, full_item, referenced, full_sent)
        full_payload = {**payload, "messages": full_messages}
        _strip_private_media_fields(payload)
        _strip_private_media_fields(full_payload)
        return payload, full_payload, referenced, full_sent

    def _prepare_media_pair(
        self,
        item: dict[str, Any],
        full_item: dict[str, Any],
        referenced: set[str],
        full_sent: set[str],
    ) -> None:
        """Turn one media item into its optimized (uuid-reference) form in
        ``item`` and its full form in ``full_item``, registering the media in
        the client-side cache. ``item``/``full_item`` are per-call owned
        shallow copies; all leaves are immutable strings."""

        fallback_url = item.pop("_fallback_image_url", None)
        full_fallback_url = full_item.pop("_fallback_image_url", None)
        uuid = str(item.get("uuid") or "")
        if not uuid:
            return
        image_url = item.get("image_url")
        if isinstance(image_url, dict):
            url = image_url.get("url")
            if isinstance(url, str) and url:
                self._remember_media(uuid, dict(image_url))
                if uuid in self._mm_cached_uuids:
                    image_url["url"] = None
                    referenced.add(uuid)
                else:
                    full_sent.add(uuid)
                return
            fallback = fallback_url or full_fallback_url
            if isinstance(fallback, str) and fallback:
                cached_media = dict(image_url)
                cached_media["url"] = fallback
                self._remember_media(uuid, cached_media)
                full_item["image_url"] = dict(cached_media)
                if uuid in self._mm_cached_uuids:
                    referenced.add(uuid)
                else:
                    item["image_url"] = dict(cached_media)
                    full_sent.add(uuid)
                return
            cached_media = self._mm_media_by_uuid.get(uuid)
            if isinstance(cached_media, dict) and isinstance(full_item.get("image_url"), dict):
                full_item["image_url"] = dict(cached_media)
                if uuid not in self._mm_cached_uuids:
                    item["image_url"] = dict(cached_media)
                    full_sent.add(uuid)
                    return
            referenced.add(uuid)
            return
        if isinstance(image_url, str) and image_url:
            self._remember_media(uuid, image_url)
            if uuid in self._mm_cached_uuids:
                item["image_url"] = None
                referenced.add(uuid)
            else:
                full_sent.add(uuid)
            return
        cached_media = self._mm_media_by_uuid.get(uuid)
        if cached_media is not None:
            full_item["image_url"] = (
                dict(cached_media) if isinstance(cached_media, dict) else cached_media
            )
            if uuid not in self._mm_cached_uuids:
                item["image_url"] = (
                    dict(cached_media) if isinstance(cached_media, dict) else cached_media
                )
                full_sent.add(uuid)
                return
        referenced.add(uuid)

    def _remember_media(self, uuid: str, media: Any) -> None:
        cache = self._mm_media_by_uuid
        if uuid in cache:
            cache.move_to_end(uuid)
        cache[uuid] = media
        while len(cache) > MEDIA_CACHE_LIMIT:
            evicted, _ = cache.popitem(last=False)
            self._mm_cached_uuids.discard(evicted)

    def _mark_vllm_media_cached(self, uuids: set[str]) -> None:
        if self._vllm_uuid_media_cache_enabled and uuids:
            self._mm_cached_uuids.update(uuids)

    def _forget_vllm_media_cached(self, uuids: set[str]) -> None:
        if uuids:
            self._mm_cached_uuids.difference_update(uuids)

    @staticmethod
    def _is_vllm_uuid_cache_miss(exc: Exception) -> bool:
        text = str(exc).lower()
        return "cache miss" in text and "data is not provided" in text


class BaseEmbeddingClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        provider_name: str = "openai",
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._provider_name = provider_name

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def aclose(self) -> None:
        await self._client.close()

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
        try:
            response = await self._client.embeddings.create(
                model=embedding_model,
                input=list(texts),
            )
        except Exception as exc:
            raise LLMProviderError(f"{self._provider_name} embedding API error: {exc}") from exc

        return EmbeddingResponse(
            embeddings=[item.embedding for item in sorted(response.data, key=lambda item: item.index)],
            model=str(response.model or embedding_model),
            provider=self._provider_name,
            raw={"response": response},
            usage=_usage(response.usage),
        )
def _media_items(payload: dict[str, Any]):
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("uuid"):
                yield item


def _strip_private_media_fields(payload: dict[str, Any]) -> None:
    for message in payload.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict):
                item.pop("_fallback_image_url", None)


def _resolve_private_media_fallbacks(payload: dict[str, Any]) -> dict[str, Any]:
    for item in _media_items(payload):
        fallback_url = item.pop("_fallback_image_url", None)
        image_url = item.get("image_url")
        if (
            isinstance(fallback_url, str)
            and fallback_url
            and isinstance(image_url, dict)
            and not image_url.get("url")
        ):
            image_url["url"] = fallback_url
    _strip_private_media_fields(payload)
    return payload


def _message_dict(message: LLMMessage | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(message, LLMMessage):
        msg: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.tool_call_id is not None:
            msg["tool_call_id"] = message.tool_call_id
        if message.tool_calls is not None:
            msg["tool_calls"] = message.tool_calls
        if message.name is not None:
            msg["name"] = message.name
        return msg
    return {
        "role": message["role"],
        "content": message.get("content", ""),
        **{k: v for k, v in message.items()
           if k in ("tool_call_id", "tool_calls", "name") and v is not None},
    }


def _chat_payload(
    messages: Sequence[LLMMessage | Mapping[str, Any]],
    *,
    model: str,
    temperature: float | None = None,
    max_tokens: int | None = None,
    tools: Sequence[dict] | None = None,
    tool_choice: str | Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [_message_dict(m) for m in messages],
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if tools is not None:
        payload["tools"] = list(tools)
        payload["tool_choice"] = tool_choice or "required"
    if extra:
        payload.update(extra)
    return payload


def _usage(usage: Any) -> dict[str, Any]:
    if not usage:
        return {}
    # Preserve provider extensions (DeepSeek hit/miss and OpenAI cached_tokens).
    if isinstance(usage, dict):
        result = dict(usage)
    else:
        dump = getattr(usage, "model_dump", None)
        if callable(dump):
            result = dump(exclude_none=True)
        else:
            fields = ("prompt_tokens", "completion_tokens", "total_tokens",
                      "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "prompt_tokens_details")
            result = {key: getattr(usage, key) for key in fields if getattr(usage, key, None) is not None}
    details = result.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        result.setdefault("prompt_cache_hit_tokens", details["cached_tokens"])
        if result.get("prompt_tokens") is not None:
            result.setdefault("prompt_cache_miss_tokens", max(0, result["prompt_tokens"] - details["cached_tokens"]))
    return result


def _is_non_retryable_client_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in {400, 401, 403, 404, 422}:
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "<400>",
            "error code: 400",
            "invalidparameter",
            "invalid_request_error",
            "invalid video file",
            "video file is too short",
            "exceeded limit",
        )
    )


def _vllm_uuid_media_cache_enabled(*, provider_name: str, base_url: str) -> bool:
    """Opt-in media UUID caching for a self-hosted vLLM-compatible endpoint."""
    del provider_name, base_url
    raw = os.environ.get("VLLM_UUID_MEDIA_CACHE")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}
