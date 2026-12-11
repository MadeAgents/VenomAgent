# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Reuse identity reads within one automatic context retrieval only."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Awaitable, Callable, ParamSpec, TypeVar

from utils.timing import latency_span, memory_read_scope


_P = ParamSpec("_P")
_T = TypeVar("_T")


@dataclass
class _Reads:
    active: bool = True
    aliases: dict[tuple[Any, str], asyncio.Task[tuple[str, ...]]] = field(default_factory=dict)
    faces: dict[tuple[Any, str], str | None] = field(default_factory=dict)


_reads: ContextVar[_Reads | None] = ContextVar("memory_retrieval_reads", default=None)


def retrieval_scope(function: Callable[_P, Awaitable[_T]]) -> Callable[_P, Awaitable[_T]]:
    @wraps(function)
    async def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        current = _reads.get()
        if current is not None and current.active:
            return await function(*args, **kwargs)
        reads = _Reads()
        token = _reads.set(reads)
        with memory_read_scope(), latency_span("memory.auto_retrieve.total", operation=function.__name__):
            try:
                return await function(*args, **kwargs)
            finally:
                reads.active = False
                _reads.reset(token)
                # Shielded readers belong to this retrieval, including when its
                # caller times out. Never leave a database read running untracked.
                tasks = tuple(reads.aliases.values())
                for task in tasks:
                    if not task.done():
                        task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

    return wrapped


