# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nearest pool neighbours of the failing proxy samples in an embedding space: exact cosine top-k per query, stable
ID tie breaks, each matched candidate kept for its most similar query. Samples that share a vector (the rows of one
image) are scored once, all queries against a block of pool vectors in one matrix product, on the Job's device.

Params (khai ``schema/methods/mining.py``; values: the Job's ``options.methods.mining.params``, resolved by the
host from ``khai.core.cv.defaults`` ``methods.mining.knn_embedding`` and the plan's policy): ``top_k``, ``max_samples``,
``similarity_threshold``, ``chunk_size``.
"""
import hashlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import numpy as np

from khai.core.cv.vocab import Device, Hook, Method
from khai.op.registry import register
from khai_data_services.ops.methods.mining.base import MiningMethod
from khai_data_services.ops.methods.mining.utils import cosine_scores

NAME = Method.KNN_EMBEDDING
NEAR = 1e-12   # block scores may differ from cosine_scores in the last bits; pairs this close below a cut-off are re-scored
LOWEST = -2.0  # below any cosine


@register(NAME)
class KnnEmbedding(MiningMethod):
    """Nearest pool neighbours of the failures in an embedding space."""

    requires = (Hook.EMBED_ONE,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """``request``: ``queries`` and ``candidates`` (sample id → unit vector) and the ``device`` to score on (the
        Job's; None: the CPU). Returns ``{"matches": [...]}``.
        """
        return {"matches": self.select(request["queries"], request["candidates"], request.get("device"))}

    def select(self, queries: Mapping[str, np.ndarray], candidates: Mapping[str, np.ndarray],
               device: str | None = None) -> list[dict[str, Any]]:
        """At most ``max_samples`` (None: every) matches ``{sample_id, similarity, query_sample_id}``, most similar
        first; raises ValueError when the vectors differ in dimension.
        """
        if not queries or not candidates:
            return []
        if len({len(vector) for vector in (*queries.values(), *candidates.values())}) != 1:
            raise ValueError("proxy and mining embedding dimensions differ")
        top_k, threshold, chunk = self.params["top_k"], self.params["similarity_threshold"], self.params["chunk_size"]
        query_vectors, query_ids = grouped(queries)
        pool_vectors, pool_ids = grouped(candidates)
        top = {key: [] for key in sorted(queries)}
        for query, vector in Blocks.on(device, query_vectors, pool_vectors, chunk).nearest(top_k, threshold):
            score = float(cosine_scores(pool_vectors[vector:vector + 1], query_vectors[query])[0])
            if score >= threshold:
                hits = [(score, key) for key in pool_ids[vector]]
                for key in query_ids[query]:
                    top[key] += hits
        best = {}
        for query, hits in top.items():
            for similarity, key in sorted(hits, key=lambda pair: (-pair[0], pair[1]))[:top_k]:
                current = best.get(key)
                if current is None or (-similarity, query) < (-current["similarity"], current["query_sample_id"]):
                    best[key] = {"sample_id": key, "similarity": similarity, "query_sample_id": query}
        ranked = sorted(best.values(), key=lambda row: (-row["similarity"], row["sample_id"]))
        return ranked if self.params["max_samples"] is None else ranked[:self.params["max_samples"]]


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


def grouped(vectors: Mapping[str, np.ndarray]) -> tuple[np.ndarray, list[list[str]]]:
    """The distinct vectors, one matrix row each, and the sorted ids of the samples that have each one (one array
    object is one vector, as ``embed`` gives the rows of one input; other arrays are found by a digest of their bytes,
    then compared exactly).
    """
    by_object: dict[int, int] = {}
    by_digest: dict[bytes, list[int]] = {}
    ids: list[list[str]] = []
    for key in sorted(vectors):
        vector = vectors[key]
        group = by_object.get(id(vector))
        if group is None:
            groups = by_digest.setdefault(hashlib.blake2b(vector.tobytes(), digest_size=16).digest(), [])
            group = next((group for group in groups if np.array_equal(vectors[ids[group][0]], vector)), None)
            if group is None:
                group = len(ids)
                groups.append(group)
                ids.append([])
            by_object[id(vector)] = group
        ids[group].append(key)
    return np.stack([vectors[keys[0]] for keys in ids]), ids


class Blocks:
    """Every query's scores against each block of pool vectors, one matrix product per block, in float64 on the CPU
    (numpy); ``on`` gives the torch version for a CUDA device.
    """

    def __init__(self, queries: np.ndarray, pool: np.ndarray, chunk: int):
        """``queries`` and ``pool``: unit vectors, one per row; ``chunk``: pool vectors per block."""
        self.queries, self.pool, self.chunk = self._matrix(queries), self._matrix(pool), chunk

    @staticmethod
    def on(device: str | None, queries: np.ndarray, pool: np.ndarray, chunk: int) -> "Blocks":
        """The blocks on ``device`` (``cuda``, ``cuda:<n>``; None or ``cpu``: the CPU)."""
        if device is None or device == Device.CPU:
            return Blocks(queries, pool, chunk)
        return TorchBlocks(queries, pool, chunk, device)

    def _matrix(self, values: np.ndarray) -> Any:
        return values

    def scores(self) -> Iterator[tuple[int, Any]]:
        """(offset of the block in the pool, queries × block scores) per block."""
        for start in range(0, len(self.pool), self.chunk):
            yield start, self.queries @ self.pool[start:start + self.chunk].T

    def nearest(self, k: int, threshold: float) -> Iterable[tuple[int, int]]:
        """(query, pool vector) index pairs that may be among a query's ``k`` nearest pool vectors at or above
        ``threshold``: every pair scoring at least the query's ``k``-th best score, ties and near ties included.
        """
        best = self._lowest(len(self.queries), k)
        for _, scores in self.scores():
            best = self._top(self._join(best, scores), k)
        cutoff = self._maximum(self._smallest(best), threshold)[:, None] - NEAR
        for start, scores in self.scores():
            queries, vectors = self._nonzero(scores >= cutoff)
            yield from zip(queries.tolist(), (vectors + start).tolist())

    def _lowest(self, rows: int, k: int) -> Any:
        return np.full((rows, k), LOWEST)

    def _join(self, best: Any, scores: Any) -> Any:
        return np.concatenate((best, scores), axis=1)

    def _top(self, scores: Any, k: int) -> Any:
        return np.partition(scores, scores.shape[1] - k, axis=1)[:, -k:]

    def _smallest(self, best: Any) -> Any:
        return best.min(axis=1)

    def _maximum(self, values: Any, floor: float) -> Any:
        return np.maximum(values, floor)

    def _nonzero(self, mask: Any) -> tuple[Any, Any]:
        return np.nonzero(mask)


class TorchBlocks(Blocks):
    """The blocks on a CUDA device (torch, float64)."""

    def __init__(self, queries: np.ndarray, pool: np.ndarray, chunk: int, device: str):
        """As ``Blocks``, with the matrices on ``device``."""
        import torch  # pylint: disable=import-outside-toplevel  # only in images whose packs run on CUDA

        self.torch, self.device = torch, torch.device(device)
        super().__init__(queries, pool, chunk)

    def _matrix(self, values: np.ndarray) -> Any:
        return self.torch.as_tensor(values, device=self.device)

    def _lowest(self, rows: int, k: int) -> Any:
        return self.torch.full((rows, k), LOWEST, dtype=self.torch.float64, device=self.device)

    def _join(self, best: Any, scores: Any) -> Any:
        return self.torch.cat((best, scores), dim=1)

    def _top(self, scores: Any, k: int) -> Any:
        return scores.topk(k, dim=1).values

    def _smallest(self, best: Any) -> Any:
        return best.min(dim=1).values

    def _maximum(self, values: Any, floor: float) -> Any:
        return values.clamp(min=floor)

    def _nonzero(self, mask: Any) -> tuple[Any, Any]:
        return self.torch.nonzero(mask, as_tuple=True)
