# Copyright 2026 OPPO

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
from typing import Any, AsyncGenerator, Mapping, Sequence

from providers.llm.base import BaseLLMClient, _chat_payload, _usage
from providers.llm.schemas import LLMMessage, LLMResponse, ToolCall

DEEPSEEK_BASE_URL = "https://api.deepseek.com"


class DeepSeekClient(BaseLLMClient):
    """DeepSeek's OpenAI-compatible chat-completions client (text, images and tools)."""

    supports_tool_streaming = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "deepseek-flash",
        base_url: str = DEEPSEEK_BASE_URL,
    ) -> None:
        if api_key is None:
            raise ValueError("api_key is required")
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            provider_name="deepseek",
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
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
    ) -> LLMResponse:
        return await self._retry_api_call(
            lambda: self._chat_impl(messages, temperature, max_tokens, thinking, reasoning_effort, tools, tool_choice, extra),
            name="chat",
        )

    async def chat_stream(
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
    ) -> AsyncGenerator[dict[str, str], None]:
        """True streaming: yields {"text": str, "reasoning": str} chunks."""
        payload = self._build_payload(messages, temperature, max_tokens, thinking, reasoning_effort, tools, tool_choice, extra, stream=True)
        payload, full_payload, referenced, full_sent = self._prepare_vllm_uuid_media_cache_payload(payload)
        try:
            stream = await self._client.chat.completions.create(**payload)
        except Exception as exc:
            if referenced and self._is_vllm_uuid_cache_miss(exc):
                self._forget_vllm_media_cached(referenced)
                stream = await self._client.chat.completions.create(**full_payload)
                self._mark_vllm_media_cached(referenced | full_sent)
            else:
                raise
        else:
            self._mark_vllm_media_cached(full_sent)
        async for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta:
                    text = delta.content or ""
                    reasoning = (
                        getattr(delta, "reasoning", None)
                        or getattr(delta, "reasoning_content", None)
                        or ""
                    )
                    tc_list = self._parse_delta_tool_calls(delta)
                    result: dict[str, Any] = {"text": text, "reasoning": reasoning}
                    if tc_list is not None:
                        result["tool_calls"] = tc_list
                    yield result

    async def complete(
        self,
        messages: Sequence[LLMMessage | Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        return await self.chat(messages, temperature=temperature, max_tokens=max_tokens, extra=extra)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _chat_impl(
        self,
        messages: Sequence[LLMMessage | Mapping[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        thinking: bool | None,
        reasoning_effort: str | None,
        tools: Sequence[dict] | None,
        tool_choice: str | Mapping[str, Any] | None,
        extra: Mapping[str, Any] | None,
    ) -> LLMResponse:
        payload = self._build_payload(messages, temperature, max_tokens, thinking, reasoning_effort, tools, tool_choice, extra, stream=False)
        payload, full_payload, referenced, full_sent = self._prepare_vllm_uuid_media_cache_payload(payload)
        try:
            response = await self._client.chat.completions.create(**payload)
        except Exception as exc:
            if referenced and self._is_vllm_uuid_cache_miss(exc):
                self._forget_vllm_media_cached(referenced)
                response = await self._client.chat.completions.create(**full_payload)
                self._mark_vllm_media_cached(referenced | full_sent)
                return self._parse_response(response)
            raise
        self._mark_vllm_media_cached(full_sent)
        return self._parse_response(response)

    def _build_payload(
        self,
        messages: Sequence[LLMMessage | Mapping[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        thinking: bool | None,
        reasoning_effort: str | None,
        tools: Sequence[dict] | None,
        tool_choice: str | Mapping[str, Any] | None,
        extra: Mapping[str, Any] | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        payload = _chat_payload(
            messages,
            model=self._model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            extra=extra,
        )
        extra_body = dict(payload.get("extra_body") or {})
        if thinking is not None:
            extra_body["thinking"] = {
                "type": "enabled" if thinking else "disabled",
            }
        if extra_body:
            payload["extra_body"] = extra_body
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if stream:
            payload["stream"] = True
        return payload

    # ------------------------------------------------------------------
    # Parsers
    # ------------------------------------------------------------------

    def _parse_response(self, response: Any) -> LLMResponse:
        choice = response.choices[0] if response.choices else None
        message = choice.message if choice else None
        text = ""
        reasoning = ""
        tool_calls: list[ToolCall] = []
        if message:
            content = message.content
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                            text = item.get("text", "")
            reasoning = (
                getattr(message, "reasoning", None)
                or getattr(message, "reasoning_content", None)
                or ""
            )
            tool_calls = self._parse_message_tool_calls(message)
        return LLMResponse(
            text=text,
            model=str(response.model or self._model),
            provider=self._provider_name,
            raw={"response": response},
            usage=_usage(response.usage),
            reasoning_content=reasoning,
            tool_calls=tool_calls,
        )

    def _parse_message_tool_calls(self, message: Any) -> list[ToolCall]:
        """Extract tool calls from a completed message."""
        raw_tool_calls = getattr(message, "tool_calls", None) or []
        results: list[ToolCall] = []
        for tc in raw_tool_calls:
            func = getattr(tc, "function", None)
            if func is None:
                continue
            try:
                args = json.loads(func.arguments) if isinstance(func.arguments, str) else (func.arguments or {})
            except (json.JSONDecodeError, TypeError):
                args = {}
            results.append(ToolCall(id=tc.id or "", name=func.name or "", arguments=args))
        return results

    def _parse_delta_tool_calls(self, delta: Any) -> list[dict] | None:
        """Extract partial tool calls from a streaming delta (for agent loop streaming support)."""
        raw = getattr(delta, "tool_calls", None)
        if not raw:
            return None
        results: list[dict] = []
        for tc in raw:
            func = getattr(tc, "function", None)
            results.append({
                "index": getattr(tc, "index", 0) or 0,
                "id": getattr(tc, "id", None) or "",
                "name": func.name if func and hasattr(func, "name") else "",
                "arguments": func.arguments if func and hasattr(func, "arguments") else "",
            })
        if not results:
            return None
        return results
