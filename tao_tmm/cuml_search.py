# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TMM cuML search and the deterministic PAS projection of its neighbors."""

import numpy as np


def cuml_neighbors(source, queries, count, *, metric):
    """Fit and query the TMM nearest-neighbors backend, returning distances and indices."""
    from cuml.neighbors import NearestNeighbors

    model = NearestNeighbors(n_neighbors=count, metric=metric)
    model.fit(source)
    return model.kneighbors(queries)


def _decisive(distances, count, min_norm, max_norm, dim):
    """Whether the first omitted cosine neighbor can affect this block's PAS top-k.

    cuML ranks by cosine distance, whereas DEFT uses FP32 dots of stored unit
    vectors. Bound the effect of deviations from unit source norms, and leave a
    margin for GPU reductions, including TF32 input rounding. Ambiguous blocks
    are rescored in full using the reference FP32 reduction.
    """
    cosine_in, cosine_out = 1.0 - distances[[count-1, -1]].astype(np.float64)
    eps = 8 * np.finfo(np.float32).eps * dim + 4 * 2.0**-11
    lower = (cosine_in - eps) * (min_norm if cosine_in - eps >= 0 else max_norm)
    upper = (cosine_out + eps) * (max_norm if cosine_out + eps >= 0 else min_norm)
    return lower > upper


def _as_host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


def cuda_scores(source, queries, rows, count, normalized, xp, *, block_size=8192):
    """Yield one batch's shortlisted FP32 scores for each query on eligible unique rows.

    Search only the requested caption rows. A few extra neighbors probe for ties
    at the cutoff. Duplicate-caption pairs are expanded after scoring by the caller.
    At most one source block is materialized at a time. Queries are batched by
    the caller to bound the result matrix. Whole tied blocks use CPU reference
    dots so arbitrary cuML tie order cannot exclude a smaller original pair ID.
    """
    n_rows = len(source) if rows is None else len(rows)
    scores = np.full((len(queries), n_rows), -np.inf, dtype=np.float32)
    if not bool(xp.isfinite(queries).all()):
        raise ValueError("Nonfinite query vectors")
    if count >= 1024:
        block_size = min(block_size, 1024)
    query_norms = xp.linalg.norm(queries, axis=1)
    host_queries = _as_host(queries)
    for start in range(0, n_rows, block_size):
        block = slice(start, min(start + block_size, n_rows))
        source_slice = block if rows is None else rows[block]
        original = source[source_slice]
        values = xp.asarray(original, dtype=xp.float32)
        if not bool(xp.isfinite(values).all()):
            raise ValueError("Nonfinite candidate similarities")
        norms = xp.linalg.norm(values, axis=1)
        if not normalized:
            values = values / xp.where(norms[:, None] == 0.0, 1.0, norms[:, None])
        lo, hi = float(norms.min()), float(norms.max())
        if not normalized and lo > 0:
            lo, hi = 1.0, 1.0
        # TMM's cosine metric is undefined at zero. DEFT's dot with a zero
        # vector is defined, so score such blocks directly.
        can_search = lo > 0 and bool((query_norms > 0).all())
        distances = neighbors = None
        if can_search:
            probe = min(len(values), 1024, count + 16)
            distances, neighbors = cuml_neighbors(values, queries, probe, metric="cosine")
            distances, neighbors = _as_host(distances), _as_host(neighbors)
        for i, query in enumerate(host_queries):
            shortlist = slice(None)
            if distances is not None and np.isfinite(distances[i]).all():
                if len(neighbors[i]) == len(values) or _decisive(distances[i], count, lo, hi, values.shape[1]):
                    shortlist = neighbors[i]
            if normalized and isinstance(original, np.ndarray):
                candidates = np.asarray(original[shortlist], dtype=np.float32)
            else:
                candidates = _as_host(values[shortlist])
            scores[i, block][shortlist] = np.einsum("ij,j->i", candidates, query)
    return scores
