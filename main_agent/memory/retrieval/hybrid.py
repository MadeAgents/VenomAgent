# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Bounded BM25 and dense recall for the memory_search tool."""
from __future__ import annotations

import asyncio
import math
import re
import unicodedata
from collections import Counter, OrderedDict


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    result = re.findall(r"[a-z0-9_]+", text)
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        result.extend(run)
        result.extend(run[i:i + 2] for i in range(len(run) - 1))
    return result


def bm25(query: str, documents: list[str]) -> list[float]:
    counts = [Counter(tokens(doc)) for doc in documents]
    lengths = [sum(c.values()) for c in counts]
    average = sum(lengths) / max(1, len(lengths)) or 1
    scores = [0.0] * len(documents)
    for term in set(tokens(query)):
        frequency = sum(term in c for c in counts)
        if not frequency:
            continue
        idf = math.log(1 + (len(counts) - frequency + 0.5) / (frequency + 0.5))
        for i, count in enumerate(counts):
            tf = count[term]
            scores[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths[i] / average))
    return scores


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("embedding dimensions differ")
    scale = math.sqrt(sum(x * x for x in a) * sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / scale if scale else 0.0


class HybridRecall:
    """Embed texts lazily; cache only in memory and never alter evidence stores.

    The caller owns the embedding client's lifetime. Missing/failed embeddings
    are reported explicitly so a lexical fallback cannot look like full recall.
    """

    def __init__(self, embedding=None, *, dense_threshold=0.35, recall_limit=100,
                 cache_size=4096, embedding_timeout=10.0):
        self.embedding = embedding
        self.dense_threshold = dense_threshold
        self.recall_limit = recall_limit
        self.cache_size = cache_size
        self.embedding_timeout = embedding_timeout
        self._cache = OrderedDict()
        self._lock = asyncio.Lock()

    async def _vectors(self, texts):
        async with self._lock:
            if self.embedding is None:
                from providers.llm import create_embedding_client_from_env
                self.embedding = create_embedding_client_from_env(allow_missing=False)
            namespace = (id(self.embedding), str(getattr(self.embedding, "model", "")))
            found = {t: self._cache[(namespace, t)] for t in texts if (namespace, t) in self._cache}
            missing = list(dict.fromkeys(t for t in texts if t not in found))
            for offset in range(0, len(missing), 64):
                batch = missing[offset:offset + 64]
                response = await self.embedding.embed(batch)
                if len(response.embeddings) != len(batch):
                    raise ValueError("incomplete embeddings")
                for text, vector in zip(batch, response.embeddings):
                    vector = [float(x) for x in vector]
                    if not vector or not all(math.isfinite(x) for x in vector):
                        raise ValueError("invalid embedding")
                    found[text] = vector
                    self._cache[(namespace, text)] = vector
                    self._cache.move_to_end((namespace, text))
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return [found[t] for t in texts]

    async def rank(self, query: str, documents: list[str]):
        if not documents:
            return [], {"bm25": "completed", "dense": "not_needed", "truncated": False}
        lexical = bm25(query, documents)
        dense = [0.0] * len(documents)
        diagnostics = {"bm25": "completed", "dense": "completed"}
        try:
            vectors = await asyncio.wait_for(self._vectors([query, *documents]), self.embedding_timeout)
            dense = [cosine(vectors[0], vector) for vector in vectors[1:]]
        except Exception as exc:
            diagnostics.update(dense="unavailable", error_type=type(exc).__name__)
        lexical_hits = sorted((i for i, score in enumerate(lexical) if score > 0),
                              key=lambda i: (-lexical[i], i))
        dense_hits = sorted((i for i, score in enumerate(dense) if score >= self.dense_threshold),
                            key=lambda i: (-dense[i], i)) if diagnostics["dense"] == "completed" else []
        diagnostics["truncated"] = any(len(hits) > self.recall_limit for hits in (lexical_hits, dense_hits))
        fused = {}
        for hits in (lexical_hits, dense_hits):
            for rank, i in enumerate(hits[:self.recall_limit], 1):
                fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)
        ranked = [{"index": i, "score": score, "bm25_score": lexical[i], "dense_score": dense[i]}
                  for i, score in sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))]
        return ranked, diagnostics


