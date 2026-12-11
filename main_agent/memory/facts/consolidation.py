# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Model-owned extraction and maintenance of long-term facts."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from main_agent.memory.models import ChunkEntry, compose_chunk_summary
from main_agent.prompts import get_prompt_manager, resolve_brain_prompt_file

logger = logging.getLogger(__name__)

@dataclass(kw_only=True)
class ConsolidationPatch:
    """Validated LLM routing output for one unified consolidation pass."""

    ops: list[dict[str, Any]] = field(default_factory=list)
    source: str = ""
    warnings: list[str] = field(default_factory=list)

class FactMaintenancePatch:
    """Compact fact-store delta; unchanged facts are intentionally omitted."""

    def __init__(
        self,
        *,
        replacements: list[dict[str, Any]] | None = None,
        delete_ids: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        self.replacements = list(replacements or [])
        self.delete_ids = list(delete_ids or [])
        self.warnings = list(warnings or [])

class Consolidator:
    """LLM-backed fact extractor.

    Chunks with ``summary_source == "brain"`` are trusted; chunks with
    ``summary_source == "brain_fallback"`` are also accepted but marked as
    low-confidence so the model can weight them more conservatively.
    """

    def __init__(self, llm_client: Any = None) -> None:
        self._llm = llm_client

    async def consolidate(
        self,
        *,
        chunks: list[ChunkEntry],
        allowed_people: tuple[str, ...],
        existing_by_person: dict[str, tuple[dict[str, Any], ...]],
        existing_general: tuple[dict[str, Any], ...],
    ) -> ConsolidationPatch:
        trusted = [c for c in chunks if c.summary_source == "brain"]
        fallback = [c for c in chunks if c.summary_source == "brain_fallback"]
        if self._llm is None or not (trusted or fallback):
            return ConsolidationPatch(warnings=["no_llm_or_trusted_chunks"])
        prompt = _prompt(
            trusted,
            fallback=fallback,
            allowed_people=allowed_people,
            existing_by_person=existing_by_person,
            existing_general=existing_general,
        )
        tag = "consolidate_all"
        try:
            text, response, latency_ms, error_msg = await self._call_llm(prompt)
        except Exception as exc:
            logger.warning("consolidator llm failed: %s", exc)
            _log_consolidation_call(prompt, "", "", "", "", latency_ms=0.0, usage={}, ok=False, error=str(exc), tag=tag)
            return ConsolidationPatch(warnings=[f"llm_error:{exc}"])
        provider = str(getattr(response, "provider", "") or "") if response is not None else ""
        model = str(getattr(response, "model", "") or "") if response is not None else ""
        usage = dict(getattr(response, "usage", {}) or {}) if response is not None else {}
        reasoning = str(getattr(response, "reasoning_content", "") or "") if response is not None else ""
        _log_consolidation_call(prompt, text, reasoning, provider, model, latency_ms=latency_ms, usage=usage, ok=True, error=error_msg, tag=tag)
        return _parse_patch(
            text,
            allowed_people=allowed_people,
            existing_by_person=existing_by_person,
            existing_general=existing_general,
        )

    async def maintain_facts(
        self,
        *,
        facts: tuple[dict[str, Any], ...],
        max_fact_chars: int,
    ) -> FactMaintenancePatch:
        if self._llm is None:
            return FactMaintenancePatch(warnings=["no_llm"])
        prompt = _fact_maintenance_prompt(facts, max_fact_chars=max_fact_chars)
        try:
            text, response, latency_ms, error_msg = await self._call_llm(
                prompt,
                max_tokens=1600,
            )
        except Exception as exc:
            logger.warning("fact maintenance llm failed: %s", exc)
            return FactMaintenancePatch(warnings=[f"llm_error:{exc}"])
        provider = str(getattr(response, "provider", "") or "") if response is not None else ""
        model = str(getattr(response, "model", "") or "") if response is not None else ""
        usage = dict(getattr(response, "usage", {}) or {}) if response is not None else {}
        reasoning = str(getattr(response, "reasoning_content", "") or "") if response is not None else ""
        _log_consolidation_call(
            prompt,
            text,
            reasoning,
            provider,
            model,
            latency_ms=latency_ms,
            usage=usage,
            ok=not bool(error_msg),
            error=error_msg,
            tag="fact_maintenance",
        )
        if error_msg:
            return FactMaintenancePatch(warnings=[f"llm_error:{error_msg}"])
        return _parse_fact_maintenance_patch(
            text,
            facts=facts,
            max_fact_chars=max_fact_chars,
        )

    async def _call_llm(
        self,
        prompt: str,
        *,
        max_tokens: int = 800,
    ) -> tuple[str, Any, float, str]:
        """Return (text, response, latency_ms, error_msg)."""
        import inspect
        import time as _time

        chat = getattr(self._llm, "chat", None)
        started = _time.perf_counter()
        if callable(chat):
            call_kwargs = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.2, "max_tokens": max_tokens}
            # Disable thinking by default — thinking models
            # consume the whole max_tokens budget on internal reasoning and leave
            # content=None. Aligns with Brain's other LLM call sites.
            try:
                params = inspect.signature(chat).parameters
                if "thinking" in params:
                    call_kwargs["thinking"] = False
                call_kwargs = {key: value for key, value in call_kwargs.items() if key in params}
            except (TypeError, ValueError):
                pass
            try:
                response = await chat(**call_kwargs)
                latency_ms = (_time.perf_counter() - started) * 1000
                return str(getattr(response, "text", "") or ""), response, latency_ms, ""
            except Exception as exc:
                latency_ms = (_time.perf_counter() - started) * 1000
                return "", None, latency_ms, str(exc)
        complete = getattr(self._llm, "complete", None)
        if callable(complete):
            try:
                response = await complete(messages=[{"role": "user", "content": prompt}], temperature=0.2, max_tokens=max_tokens)
                latency_ms = (_time.perf_counter() - started) * 1000
                return str(getattr(response, "text", "") or ""), response, latency_ms, ""
            except Exception as exc:
                latency_ms = (_time.perf_counter() - started) * 1000
                return "", None, latency_ms, str(exc)
        raise TypeError("llm_client must provide chat() or complete()")

def _compact_consolidation_chunk(
    chunk: ChunkEntry,
    *,
    max_chars: int,
) -> ChunkEntry:
    uncertainty = tuple(
        _clip_text(str(item or "").strip(), 300)
        for item in chunk.uncertainty[:10]
        if str(item or "").strip()
    )
    if len(chunk.summary) <= max_chars:
        return replace(chunk, uncertainty=uncertainty)

    semantic = _clip_text(str(chunk.semantic_summary or "").strip(), max_chars)
    compact = compose_chunk_summary(dialogue=[], semantic_summary=semantic).strip()
    chosen_dialogue: list[dict[str, Any]] = []
    for turn in reversed(chunk.dialogue):
        candidate_dialogue = [dict(turn), *chosen_dialogue]
        candidate = compose_chunk_summary(
            dialogue=candidate_dialogue,
            semantic_summary=semantic,
        ).strip()
        if len(candidate) > max_chars:
            break
        chosen_dialogue = candidate_dialogue
        compact = candidate
    if not compact:
        compact = _clip_middle(chunk.summary, max_chars)
    return replace(
        chunk,
        summary=_clip_middle(compact, max_chars),
        uncertainty=uncertainty,
    )

def _clip_text(value: str, max_chars: int) -> str:
    text = str(value or "")
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[:max_chars]
    return text[:max_chars - 1].rstrip() + "…"

def _clip_middle(value: str, max_chars: int) -> str:
    text = str(value or "")
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[:max_chars]
    marker = "\n…（内容已截断）…\n"
    if max_chars <= len(marker) + 2:
        return _clip_text(text, max_chars)
    head = int((max_chars - len(marker)) * 0.7)
    tail = max_chars - len(marker) - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()

def _bounded_fact_records(
    records: Any,
    *,
    limit: int,
    max_fact_chars: int,
    person_id: str = "",
) -> tuple[dict[str, Any], ...]:
    if limit <= 0:
        return ()
    bounded: list[dict[str, Any]] = []
    for index, item in enumerate(records or ()):
        text = _clip_text(_fact_record_text(item), max_fact_chars)
        if not text:
            continue
        record = dict(item) if isinstance(item, dict) else {}
        record["id"] = _fact_record_id(item) or f"existing_{person_id or 'general'}_{index}"
        record["person_id"] = person_id
        record["text"] = text
        bounded.append(record)
        if len(bounded) >= limit:
            break
    return tuple(bounded)

def _bounded_person_fact_records(
    records_by_person: dict[str, Any],
    *,
    people: tuple[str, ...],
    per_person_limit: int,
    total_limit: int,
    max_fact_chars: int,
) -> dict[str, tuple[dict[str, Any], ...]]:
    if per_person_limit <= 0 or total_limit <= 0:
        return {person_id: () for person_id in people}
    candidates = {
        person_id: list(_bounded_fact_records(
            records_by_person.get(person_id, ()),
            limit=per_person_limit,
            max_fact_chars=max_fact_chars,
            person_id=person_id,
        ))
        for person_id in people
    }
    selected = {person_id: [] for person_id in people}
    for index in range(per_person_limit):
        for person_id in people:
            records = candidates[person_id]
            if index < len(records):
                selected[person_id].append(records[index])
                if sum(len(items) for items in selected.values()) >= total_limit:
                    return {
                        key: tuple(items)
                        for key, items in selected.items()
                    }
    return {key: tuple(items) for key, items in selected.items()}

def _consolidation_prompt_length(
    chunks: list[ChunkEntry],
    *,
    allowed_people: tuple[str, ...],
    existing_by_person: dict[str, tuple[dict[str, Any], ...]],
    existing_general: tuple[dict[str, Any], ...],
) -> int:
    trusted = [chunk for chunk in chunks if chunk.summary_source == "brain"]
    fallback = [chunk for chunk in chunks if chunk.summary_source == "brain_fallback"]
    return len(_prompt(
        trusted,
        fallback=fallback,
        allowed_people=allowed_people,
        existing_by_person=existing_by_person,
        existing_general=existing_general,
    ))

def _prompt(
    chunks: list[ChunkEntry],
    *,
    allowed_people: tuple[str, ...],
    existing_by_person: dict[str, tuple[dict[str, Any], ...]],
    existing_general: tuple[dict[str, Any], ...],
    fallback: list[ChunkEntry] | None = None,
) -> str:
    fallback = fallback or []
    rendered = get_prompt_manager().render(
        "memory_consolidate",
        file=resolve_brain_prompt_file(),
        allowed_people=allowed_people,
        existing_by_person=_normalize_fact_records_by_person(existing_by_person),
        existing_general=_normalize_fact_records(existing_general, person_id=""),
        chunks=chunks,
        fallback_chunks=fallback,
    )
    return "\n\n".join(
        str(rendered.get(key) or "").strip()
        for key in ("system", "user")
        if str(rendered.get(key) or "").strip()
    ).strip()

def _parse_patch(
    text: str,
    *,
    allowed_people: tuple[str, ...],
    existing_by_person: dict[str, tuple[dict[str, Any], ...]],
    existing_general: tuple[dict[str, Any], ...],
) -> ConsolidationPatch:
    import json
    import re

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return ConsolidationPatch(warnings=["invalid_json"])
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return ConsolidationPatch(warnings=["invalid_json"])
    if not isinstance(parsed, dict):
        return ConsolidationPatch(warnings=["invalid_json"])
    raw_ops = parsed.get("ops")
    if not isinstance(raw_ops, list):
        return ConsolidationPatch(warnings=["invalid_facts"])

    allowed = set(allowed_people)
    warnings: list[str] = []
    existing_text_by_person = {
        person_id: {_normalize_fact(_fact_record_text(item)) for item in records}
        for person_id, records in existing_by_person.items()
    }
    existing_general_text = {_normalize_fact(_fact_record_text(item)) for item in existing_general}
    known_fact_ids = {
        _fact_record_id(item)
        for records in existing_by_person.values()
        for item in records
    }
    known_fact_ids.update(_fact_record_id(item) for item in existing_general)
    known_fact_ids.discard("")
    duplicate_ids = {
        _fact_record_id(record): list(record.get("duplicate_fact_ids") or [])
        for records in [*existing_by_person.values(), existing_general]
        for record in records
        if isinstance(record, dict)
    }

    ops: list[dict[str, Any]] = []
    for item in raw_ops:
        if not isinstance(item, dict):
            warnings.append("invalid_op")
            continue
        kind = str(item.get("op") or "").strip()
        if kind == "add":
            person_id = str(item.get("subject_id") or item.get("person_id") or "").strip()
            text = str(item.get("text") or "").strip()
            if person_id and person_id not in allowed:
                warnings.append(f"unknown_person_id:{person_id}")
                continue
            if not text:
                warnings.append("empty_fact")
                continue
            normalized = _normalize_fact(text)
            existing = existing_text_by_person.setdefault(person_id, set()) if person_id else existing_general_text
            if normalized in existing:
                continue
            existing.add(normalized)
            ops.append({"op": "add", "person_id": person_id, "text": text})
        elif kind == "deactivate":
            fact_id = str(item.get("fact_id") or "").strip()
            reason = str(item.get("reason") or "").strip()
            if reason not in {"superseded", "rejected"}:
                warnings.append(f"invalid_reason:{reason or '<empty>'}")
                continue
            if fact_id not in known_fact_ids:
                warnings.append(f"unknown_fact_id:{fact_id or '<empty>'}")
                continue
            ops.append({"op": "deactivate", "fact_id": fact_id, "reason": reason})
            # These IDs come from the bounded store result, never from the LLM.
            # Retire visible duplicates together so an old alias cannot revive
            # a fact that consolidation has just superseded.
            for duplicate_id in duplicate_ids.get(fact_id, []):
                ops.append({"op": "deactivate", "fact_id": duplicate_id, "reason": reason})
        else:
            warnings.append(f"invalid_op:{kind or '<empty>'}")
            continue
    return ConsolidationPatch(
        ops=ops,
        source="consolidate_all",
        warnings=warnings,
    )

def _fact_maintenance_prompt(
    facts: tuple[dict[str, Any], ...],
    *,
    max_fact_chars: int,
) -> str:
    compact_facts = [
        {
            "id": _fact_record_id(item),
            "person_id": str(item.get("person_id") or ""),
            "text": _fact_record_text(item),
        }
        for item in facts
    ]
    return (
        "你负责整理现有长期事实。只处理明确的重复、可安全合并的同类事实、"
        "以及事实集合内部能够明确判断的新旧冲突。不要根据常识猜测，不要删除仍然有效的独立事实。\n"
        "未变化的事实不要输出。输出严格 JSON，顶层只能是 {\"changes\": [...]}。\n"
        "changes 只支持 add、delete、merge、update 四种 op。\n"
        "add：增加输入事实已经明确支持、但当前尚未单独保存的事实。"
        '格式：{"op":"add","person_id":"person_0001","text":"新增事实"}。\n'
        "delete：物理删除确定重复或确定错误、且不需要替代文本的事实。"
        '格式：{"op":"delete","ids":["fact_a"]}。\n'
        "merge：把同一 person_id 下两条或更多事实合并成一条，原事实会被物理删除。"
        '格式：{"op":"merge","ids":["fact_a","fact_b"],"text":"合并后的事实"}。\n'
        "update：改写或矫正一条事实，原事实会被物理删除。"
        '格式：{"op":"update","id":"fact_a","text":"改写后的事实"}。\n'
        "add 的 person_id 必须已出现在输入中，通用事实使用空字符串。"
        "merge 只能合并相同 person_id 的事实；不要输出未变化的事实。\n"
        f"每条新事实最多 {max_fact_chars} 个字符，一条只表达一个事实。"
        "如果无需修改，输出 {\"changes\":[]}。\n\n"
        "示例一，增加事实：\n"
        '{"changes":[{"op":"add","person_id":"person_0001","text":"用户正在长期学习日语。"}]}\n'
        "示例二，删除重复或错误事实：\n"
        '{"changes":[{"op":"delete","ids":["fact_duplicate"]}]}\n'
        "示例三，合并重复事实：\n"
        '{"changes":[{"op":"merge","ids":["fact_a","fact_b"],"text":"用户喜欢喝茶。"}]}\n'
        "示例四，改写事实：\n"
        '{"changes":[{"op":"update","id":"fact_old","text":"用户现在使用新的工作地址。"}]}\n\n'
        "现有 active facts：\n"
        + json.dumps(compact_facts, ensure_ascii=False, separators=(",", ":"))
    )

def _parse_fact_maintenance_patch(
    text: str,
    *,
    facts: tuple[dict[str, Any], ...],
    max_fact_chars: int,
) -> FactMaintenancePatch:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        import re
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return FactMaintenancePatch(warnings=["invalid_json"])
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return FactMaintenancePatch(warnings=["invalid_json"])
    if not isinstance(parsed, dict):
        return FactMaintenancePatch(warnings=["invalid_json"])
    raw_changes = parsed.get("changes")
    if not isinstance(raw_changes, list):
        return FactMaintenancePatch(warnings=["invalid_patch"])

    known = {
        _fact_record_id(item): item
        for item in facts
        if _fact_record_id(item)
    }
    warnings: list[str] = []
    replacements: list[dict[str, Any]] = []
    delete_ids: list[str] = []
    consumed: set[str] = set()
    existing_text = {
        (str(item.get("person_id") or "").strip(), _normalize_fact(_fact_record_text(item)))
        for item in facts
    }
    known_people = {str(item.get("person_id") or "").strip() for item in facts}
    for item in raw_changes:
        if not isinstance(item, dict):
            warnings.append("invalid_change")
            continue
        op = str(item.get("op") or "").strip().lower()
        if op == "add":
            person_id = str(item.get("person_id") or "").strip()
            fact_text = str(item.get("text") or "").strip()
            if person_id not in known_people:
                warnings.append("unknown_add_person")
                continue
            if not fact_text or len(fact_text) > max_fact_chars:
                warnings.append("invalid_add_text")
                continue
            key = (person_id, _normalize_fact(fact_text))
            if key in existing_text:
                continue
            existing_text.add(key)
            replacements.append({
                "source_fact_ids": [],
                "person_id": person_id,
                "text": fact_text,
            })
            continue

        if op == "update":
            source_ids = [str(item.get("id") or "").strip()]
        else:
            raw_ids = item.get("ids")
            if not isinstance(raw_ids, list):
                warnings.append(f"invalid_{op or 'unknown'}_ids")
                continue
            source_ids = list(dict.fromkeys(
                str(value or "").strip()
                for value in raw_ids
                if str(value or "").strip()
            ))
        if not source_ids or any(source_id not in known for source_id in source_ids):
            warnings.append(f"unknown_{op or 'change'}_source")
            continue
        if any(source_id in consumed for source_id in source_ids):
            warnings.append("change_source_reused")
            continue
        if op == "delete":
            consumed.update(source_ids)
            delete_ids.extend(source_ids)
            continue
        if op not in {"merge", "update"}:
            warnings.append(f"invalid_op:{op or '<empty>'}")
            continue
        if op == "merge" and len(source_ids) < 2:
            warnings.append("merge_requires_multiple_ids")
            continue
        if op == "update" and len(source_ids) != 1:
            warnings.append("update_requires_one_id")
            continue
        source_people = {
            str(known[source_id].get("person_id") or "").strip()
            for source_id in source_ids
        }
        if len(source_people) != 1:
            warnings.append("change_person_mismatch")
            continue
        fact_text = str(item.get("text") or "").strip()
        if not fact_text or len(fact_text) > max_fact_chars:
            warnings.append("invalid_change_text")
            continue
        consumed.update(source_ids)
        replacements.append({
            "source_fact_ids": source_ids,
            "person_id": next(iter(source_people)),
            "text": fact_text,
        })
    return FactMaintenancePatch(
        replacements=replacements,
        delete_ids=list(dict.fromkeys(delete_ids)),
        warnings=warnings,
    )

def _normalize_fact(value: str) -> str:
    return " ".join(str(value or "").strip().lower().split())

def _fact_snapshot_hash(facts: tuple[dict[str, Any], ...]) -> str:
    rows = sorted(
        (
            _fact_record_id(item),
            str(item.get("person_id") or ""),
            _fact_record_text(item),
            int(item.get("updated_at_ms") or 0),
        )
        for item in facts
    )
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _fact_record_id(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("id") or "").strip()
    return ""

def _fact_record_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("text") or item.get("fact") or "").strip()
    return str(item or "").strip()

def _normalize_fact_records_by_person(records_by_person: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    return {
        str(person_id): _normalize_fact_records(records, person_id=str(person_id))
        for person_id, records in records_by_person.items()
    }

def _normalize_fact_records(records: Any, *, person_id: str) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for index, item in enumerate(records or ()):
        fact_id = _fact_record_id(item)
        text = _fact_record_text(item)
        if not fact_id:
            fact_id = f"existing_{person_id or 'general'}_{index}"
        if text:
            result.append({"id": fact_id, "person_id": person_id, "text": text})
    return result

def _create_default_consolidator() -> Consolidator:
    try:
        from providers.llm import create_memory_client_from_env
    except Exception:
        return Consolidator(llm_client=None)
    try:
        client = create_memory_client_from_env(allow_missing=True)
    except Exception:
        logger.exception("Memory backend failed to create LLM client for consolidation")
        client = None
    return Consolidator(llm_client=client)

def _log_consolidation_call(
    prompt: str,
    response_text: str,
    reasoning_text: str,
    provider: str,
    model: str,
    *,
    latency_ms: float,
    usage,
    ok: bool,
    error: str,
    tag: str,
) -> None:
    """Record a memory consolidation LLM call through unified telemetry."""
    try:
        from utils.telemetry import record_llm_observation

        record_llm_observation(
            component="memory",
            tag=tag,
            purpose="memory_consolidation",
            messages=[{"role": "user", "content": prompt}],
            response_text=response_text,
            tool_calls=[],
            reasoning_text=reasoning_text,
            provider=provider,
            model=model,
            latency_ms=latency_ms,
            usage=usage or {},
            ok=ok,
            error=error,
            context_manifest={},
            span_name="llm.memory_consolidation",
            span_blocking=True,
            span_attributes={"tag": tag},
        )
    except Exception:
        pass
