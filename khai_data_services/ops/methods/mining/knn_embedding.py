# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nearest pool neighbours of the failing proxy samples in an embedding space: exact cosine top-k per query, stable
ID tie breaks, each matched candidate kept for its most similar query.

Params (khai ``schema/methods/mining.py``; values: the Job's ``options.methods.mining.params``, resolved by the
host from ``khai.core.cv.defaults`` ``methods.mining.knn_embedding`` and the plan's policy): ``top_k``, ``max_samples``,
``similarity_threshold``, ``chunk_size``.
"""
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np

from khai.core.cv.vocab import Hook, Method
from khai.op.registry import register
from khai_data_services.ops.methods.mining.base import MiningMethod
from khai_data_services.ops.methods.mining.utils import cosine_scores

NAME = Method.KNN_EMBEDDING


@register(NAME)
class KnnEmbedding(MiningMethod):
    """Nearest pool neighbours of the failures in an embedding space."""

    requires = (Hook.EMBED_ONE,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """``request``: ``queries`` and ``candidates`` (sample id → unit vector). Returns ``{"matches": [...]}``."""
        return {"matches": self.select(request["queries"], request["candidates"])}

    def select(self, queries: Mapping[str, np.ndarray], candidates: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
        """At most ``max_samples`` matches ``{sample_id, similarity, query_sample_id}``, most similar first; raises
        ValueError when the vectors differ in dimension.
        """
        if not queries or not candidates:
            return []
        if len({len(vector) for vector in (*queries.values(), *candidates.values())}) != 1:
            raise ValueError("proxy and mining embedding dimensions differ")
        top_k, threshold, chunk = self.params["top_k"], self.params["similarity_threshold"], self.params["chunk_size"]
        top = {key: [] for key in sorted(queries)}
        for query, part, scores in cosine_blocks(queries, candidates, chunk):
            hits = [(float(score), key) for score, key in zip(scores, part) if score >= threshold]
            top[query] = sorted(top[query] + hits, key=lambda pair: (-pair[0], pair[1]))[:top_k]
        best = {}
        for query, hits in top.items():
            for similarity, key in hits:
                current = best.get(key)
                if current is None or (-similarity, query) < (-current["similarity"], current["query_sample_id"]):
                    best[key] = {"sample_id": key, "similarity": similarity, "query_sample_id": query}
        return sorted(best.values(), key=lambda row: (-row["similarity"], row["sample_id"]))[:self.params["max_samples"]]


def select_neighbors(queries: Mapping[str, np.ndarray], candidates: Mapping[str, np.ndarray],
                     params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``KnnEmbedding`` with complete ``params`` (validated; nothing is filled in from defaults)."""
    return KnnEmbedding(params).select(queries, candidates)


def cosine_blocks(
    queries: Mapping[str, np.ndarray], candidates: Mapping[str, np.ndarray], chunk_size: int,
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[tuple[str, list[str], np.ndarray]]:
    """Yield exact normalized-vector scores without building a query-by-pool matrix."""
    check = check_cancelled or (lambda: None)
    ids = sorted(candidates)
    for offset in range(0, len(ids), chunk_size):
        check()
        part = ids[offset:offset + chunk_size]
        matrix = np.stack([candidates[key] for key in part])
        for query in sorted(queries):
            check()
            yield query, part, cosine_scores(matrix, queries[query])
