# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Strict native-tool assembly and incremental decoding of speak(text)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from .schemas import LLMResponse, LLMStreamEvent, ToolCall


logger = logging.getLogger(__name__)


class StreamParseError(ValueError):
    pass


def _unique_speak_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Keep buffered speak arguments as strict about duplicate keys as speech decoding."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StreamParseError(f"Duplicate speak argument: {key}")
        result[key] = value
    return result


class SpeakTextDecoder:
    """Decode exactly {"text": "..."}, retaining incomplete JSON escapes.

    No repaired JSON is ever spoken. A Unicode surrogate pair is released
    only when both halves arrive; duplicate keys and extra fields fail.
    """

    def __init__(self) -> None:
        self.state = "object"
        self.key = ""
        self.text = ""
        self.escape = ""
        self.high_surrogate: int | None = None

    def feed(self, fragment: str) -> str:
        output: list[str] = []
        for char in fragment:
            if self.state in {"key", "text"}:
                decoded = self._string_char(char)
                if decoded is None:
                    continue
                if self.state == "key":
                    self.key += decoded
                else:
                    self.text += decoded
                    output.append(decoded)
                continue
            if self.state == "extra":
                # speak's schema allows optional fields after text (delivery).
                # Speech decoding already ended at the text closing quote;
                # consume the remaining arguments without emitting them.
                continue
            if char.isspace():
                continue
            expected, next_state = {
                "object": ("{", "key_start"),
                "key_start": ('"', "key"),
                "colon": (":", "text_start"),
                "text_start": ('"', "text"),
                "close": ("}", "done"),
                "done": ("", "done"),
            }[self.state]
            if self.state == "close" and char == ",":
                self.state = "extra"
                continue
            if char != expected:
                raise StreamParseError(f"Invalid speak JSON at {self.state}")
            self.state = next_state
        return "".join(output)

    def _string_char(self, char: str) -> str | None:
        if self.escape:
            self.escape += char
            if self.escape == "\\u" or (self.escape.startswith("\\u") and len(self.escape) < 6):
                return None
            try:
                decoded = json.loads('"' + self.escape + '"')
            except ValueError as exc:
                raise StreamParseError("Invalid JSON string escape") from exc
            self.escape = ""
            code = ord(decoded)
            if 0xD800 <= code <= 0xDBFF:
                if self.high_surrogate is not None:
                    raise StreamParseError("Unpaired Unicode surrogate")
                self.high_surrogate = code
                return None
            if 0xDC00 <= code <= 0xDFFF:
                if self.high_surrogate is None:
                    raise StreamParseError("Unpaired Unicode surrogate")
                decoded = chr(0x10000 + ((self.high_surrogate - 0xD800) << 10) + code - 0xDC00)
                self.high_surrogate = None
            elif self.high_surrogate is not None:
                raise StreamParseError("Unpaired Unicode surrogate")
            return decoded
        if char == "\\":
            self.escape = "\\"
            return None
        if self.high_surrogate is not None:
            raise StreamParseError("Unpaired Unicode surrogate")
        if char == '"':
            if self.state == "key":
                if self.key != "text":
                    raise StreamParseError("speak requires only a text field")
                self.state = "colon"
            else:
                self.state = "close"
            return None
        if ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF:
            raise StreamParseError("Invalid JSON string character")
        return char


@dataclass
class _ToolBuffer:
    id: str = ""
    name: str = ""
    arguments: str = ""
    decoded_offset: int = 0
    decoder: SpeakTextDecoder | None = None
    fallback_id: str = field(default_factory=lambda: "call_" + uuid4().hex[:12])


class StreamAccumulator:
    def __init__(self, *, provider: str, model: str,
                 empty_argument_tools: frozenset[str] = frozenset()) -> None:
        self.provider, self.model = provider, model
        self._empty_argument_tools = empty_argument_tools
        self.started_at = time.perf_counter()
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, _ToolBuffer] = {}
        self._speech_index: int | None = None
        self.finish_reason = ""
        self.usage: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {
            "first_event_ms": None, "first_token_ms": None,
            "first_argument_ms": None, "first_speech_text_ms": None,
            "total_ms": None, "retries": 0, "parse_success": False,
        }

    def _mark(self, name: str) -> None:
        if self.metrics[name] is None:
            self.metrics[name] = round((time.perf_counter() - self.started_at) * 1000, 3)

    def feed(self, event: LLMStreamEvent, *, decode_speech: bool = True) -> str:
        self.metrics["retries"] = max(self.metrics["retries"], event.attempt - 1)
        if event.event_type == "retry":
            return ""
        self._mark("first_event_ms")
        if event.text or event.reasoning or any(c.name or c.arguments for c in event.tool_calls):
            self._mark("first_token_ms")
        self.text.append(event.text)
        self.reasoning.append(event.reasoning)
        self.model = event.model or self.model
        self.usage.update(event.usage)
        if event.finish_reason:
            self.finish_reason = event.finish_reason
        for delta in event.tool_calls:
            if not isinstance(delta.index, int) or delta.index < 0:
                raise StreamParseError("Tool delta is missing a valid index")
            call = self.calls.setdefault(delta.index, _ToolBuffer())
            if delta.id:
                if call.id and call.id != delta.id:
                    raise StreamParseError("Tool call id changed mid-stream")
                call.id = delta.id
            call.name += delta.name
            call.arguments += delta.arguments
            if len(call.arguments) > 256_000:
                raise StreamParseError("Tool arguments exceed stream buffer limit")
            if delta.arguments:
                self._mark("first_argument_ms")
        # Start one speak as soon as it arrives, regardless of model order.
        # Pin its index so interleaved calls cannot switch the speech stream.
        if not decode_speech:
            return ""
        if self._speech_index is None:
            self._speech_index = next(
                (index for index in sorted(self.calls) if self.calls[index].name == "speak"),
                None,
            )
        if self._speech_index is None:
            return ""
        call = self.calls[self._speech_index]
        if call.name != "speak":
            raise StreamParseError("Speaking tool name changed mid-stream")
        if call.decoder is None:
            call.decoder = SpeakTextDecoder()
        delta_text = call.decoder.feed(call.arguments[call.decoded_offset:])
        call.decoded_offset = len(call.arguments)
        if delta_text:
            self._mark("first_speech_text_ms")
        return delta_text

    def record_diagnostics(self) -> None:
        buffers = [self.calls[index] for index in sorted(self.calls)]
        speech = self.calls[self._speech_index] if self._speech_index is not None else None
        self.metrics.update(
            provider=self.provider, model=self.model, finish_reason=self.finish_reason,
            prompt_tokens=self.usage.get("prompt_tokens", 0),
            completion_tokens=self.usage.get("completion_tokens", 0),
            total_tokens=self.usage.get("total_tokens", 0),
            tool_names=[call.name for call in buffers],
            tool_argument_lengths=[len(call.arguments) for call in buffers],
            tool_arguments_blank=[not call.arguments.strip() for call in buffers],
            streamed_speech_call_id=(speech.id or speech.fallback_id) if speech else "",
        )

    def finish(self, *, speak_parameters: dict[str, Any] | None = None) -> LLMResponse:
        self.record_diagnostics()
        if self.finish_reason not in {"stop", "tool_calls", "function_call"}:
            raise StreamParseError(f"Incomplete LLM stream (finish_reason={self.finish_reason!r})")
        calls: list[ToolCall] = []
        for index in sorted(self.calls):
            call = self.calls[index]
            try:
                arguments = ({} if call.name in self._empty_argument_tools and not call.arguments.strip()
                             else json.loads(call.arguments, object_pairs_hook=(
                                 _unique_speak_fields if call.name == "speak" else None)))
            except ValueError as exc:
                raise StreamParseError(f"Invalid arguments for tool {call.name!r}") from exc
            if not call.name or not isinstance(arguments, dict):
                raise StreamParseError("Tool call requires a name and object arguments")
            if call.name == "speak":
                if not isinstance(arguments.get("text"), str) or not arguments["text"].strip():
                    raise StreamParseError("speak requires non-empty text")
                if speak_parameters is None and set(arguments) != {"text"}:
                    raise StreamParseError("speak requires only a text field without a tool schema")
                # Validate speak's object/string fields against this round's
                # tool definition, including nested delivery arguments.
                pending = [(arguments, speak_parameters, "speak")] if speak_parameters is not None else []
                while pending:
                    value, schema, path = pending.pop()
                    if schema.get("type") == "string" and not isinstance(value, str):
                        raise StreamParseError(f"{path} must be a string")
                    if schema.get("type") != "object":
                        continue
                    if not isinstance(value, dict):
                        raise StreamParseError(f"{path} must be an object")
                    properties = schema.get("properties", {})
                    if set(schema.get("required", ())) - value.keys():
                        raise StreamParseError(f"{path} is missing required arguments")
                    if schema.get("additionalProperties") is False and value.keys() - properties.keys():
                        raise StreamParseError(f"{path} contains unknown arguments")
                    pending.extend((item, properties[key], f"{path}.{key}")
                                   for key, item in value.items() if key in properties)
                if call.decoder is not None and (call.decoder.state not in {"done", "extra"} or call.decoder.text != arguments["text"]):
                    raise StreamParseError("Incremental speech differs from final arguments")
            calls.append(ToolCall(id=call.id or call.fallback_id, name=call.name, arguments=arguments))
        self.metrics["total_ms"] = round((time.perf_counter() - self.started_at) * 1000, 3)
        self.metrics["parse_success"] = True
        return LLMResponse(
            text="".join(self.text), reasoning_content="".join(self.reasoning),
            model=self.model, provider=self.provider, usage=self.usage,
            tool_calls=calls, raw={"stream_metrics": dict(self.metrics)},
        )


async def collect_stream(
    client: Any, messages: Any, *,
    on_speech_delta: Callable[[str], Awaitable[None]] | None = None,
    **options: Any,
) -> LLMResponse:
    functions = {t.get("function", {}).get("name"): t.get("function", {})
                 for t in options.get("tools", ())}
    empty_argument_tools = frozenset(
        name for name, function in functions.items()
        if function.get("parameters", {}).get("type") == "object"
        and function["parameters"].get("properties") == {}
        and function["parameters"].get("additionalProperties") is False
        and not function["parameters"].get("required")
    )
    started_at = time.perf_counter()
    retry_errors: list[str] = []
    # Current-round tools only execute after this collector returns successfully.
    # Once a speech callback is invoked, even a failed callback may have emitted output.
    speech_submitted = False
    for parse_attempt in range(2):
        accumulator = StreamAccumulator(provider=client.provider_name, model=client.model,
                                        empty_argument_tools=empty_argument_tools)
        accumulator.started_at = started_at
        accumulator.metrics.update(max_tokens=options.get("max_tokens"),
                                   parse_retries=parse_attempt, parse_retry_errors=list(retry_errors))
        stream = client.stream_events(messages, **options)
        try:
            async for event in stream:
                delta = accumulator.feed(event, decode_speech=on_speech_delta is not None and "speak" in functions)
                if delta and on_speech_delta is not None:
                    speech_submitted = True
                    await on_speech_delta(delta)
            return accumulator.finish(speak_parameters=functions.get("speak", {}).get("parameters"))
        except BaseException as exc:
            accumulator.record_diagnostics()
            accumulator.metrics["total_ms"] = round((time.perf_counter() - started_at) * 1000, 3)
            accumulator.metrics["speech_submitted"] = speech_submitted
            exc.stream_metrics = dict(accumulator.metrics)
            if isinstance(exc, StreamParseError):
                diagnostics = json.dumps(accumulator.metrics, ensure_ascii=False)
                if parse_attempt == 0 and not speech_submitted:
                    retry_errors.append(f"{exc}; diagnostics={diagnostics}")
                    logger.warning("Retrying LLM tool stream once: %s; diagnostics=%s", exc, diagnostics)
                    continue
                if hasattr(exc, "add_note"):
                    exc.add_note(f"LLM stream diagnostics: {diagnostics}")
            raise
        finally:
            await stream.aclose()
