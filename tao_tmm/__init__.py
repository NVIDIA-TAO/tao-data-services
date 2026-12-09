# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact cosine search shared by TMM nearest_neighbors and PAS mining."""

from contextlib import nullcontext
from importlib.util import find_spec
from operator import index

import numpy as np
from .cuml_search import cuml_neighbors, cuda_scores


def search_device(device):
    """Choose the installed TMM CUDA backend when available for a live mining job."""
    if device == "auto":
        if find_spec("cupy") is None or find_spec("cuml") is None:
            return "cpu"
        import cupy
        try:
            return "cuda" if cupy.cuda.runtime.getDeviceCount() else "cpu"
        except cupy.cuda.runtime.CUDARuntimeError:
            return "cpu"
    if device in ("cpu", "cuda") or (isinstance(device, str) and device.startswith("cuda:") and device[5:].isdigit()):
        return device
    raise ValueError(f"Unknown TMM search device: {device}")


def _indices(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional array of integer indices")
    return values.astype(np.int64, copy=False)


def _unit_rows(vectors, xp):
    norms = xp.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / xp.where(norms == 0, 1, norms)


def _top_indices(scores, ids, count):
    # Include every tie at the boundary before selecting by original ID.
    if count < len(scores):
        cutoff = np.partition(scores, len(scores) - count)[-count]
        candidates = np.flatnonzero(scores >= cutoff)
    else:
        candidates = np.arange(len(scores))
    order = np.lexsort((ids[candidates], -scores[candidates]))
    return candidates[order[:count]]


def _cpu_scores(source, batch, rows, normalized):
    n_rows = len(source) if rows is None else len(rows)
    scores = np.empty((len(batch), n_rows), dtype=np.float32)
    for offset in range(0, n_rows, 32768):
        block = slice(offset, min(offset + 32768, n_rows))
        values = np.asarray(source[block if rows is None else rows[block]], dtype=np.float32)
        if not normalized:
            values = _unit_rows(values, np)
        if len(batch) == 1:
            scores[0, block] = np.einsum("ij,j->i", values, batch[0])
        else:
            scores[:, block] = batch @ values.T
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite candidate similarities")
    return scores


def nearest_cosine(source_vectors, query_vector, count, *, source_rows=None,
                   source_ids=None, normalized=True, device="cpu"):
    """Return NumPy arrays of nearest IDs and descending FP32 cosine scores.

    A 1-D query returns 1-D results. A matrix returns one result row per query.
    The source matrix can be a memory map. Only the requested source_rows are
    read, and repeated rows are scored once per query. source_ids identifies the
    corresponding candidates and breaks score ties in ascending numeric order.
    By default these IDs are the source row indices.

    DEFT stores unit vectors; normalized=True retains their original FP32 dot
    products. Use normalized=False for ordinary, unnormalized TMM embeddings.
    CUDA uses TMM's cuML nearest neighbors with bounded source blocks; CPU
    implements the archived DEFT FP32 replay without GPU dependencies.
    """
    if device == "cpu":
        xp, context = np, nullcontext()
    elif device == "cuda" or device.startswith("cuda:"):
        import cupy as xp
        context = xp.cuda.Device(int(device.split(":")[1])) if ":" in device else nullcontext()
    else:
        raise ValueError(f"Unsupported nearest-neighbor device: {device}")

    if len(source_vectors.shape) != 2:
        raise ValueError("source_vectors must be a matrix")
    rows = inverse = None
    if source_rows is not None:
        source_rows = _indices(source_rows, "source_rows")
        if source_rows.size and (source_rows.min() < 0 or source_rows.max() >= len(source_vectors)):
            raise ValueError("source_rows contains a row outside the embedding matrix")
        rows, inverse = np.unique(source_rows, return_inverse=True)
    n_candidates = len(source_vectors) if source_rows is None else len(source_rows)
    if source_ids is not None:
        source_ids = _indices(source_ids, "source_ids")
        if len(source_ids) != n_candidates:
            raise ValueError("source_ids must have one ID per candidate")
    count = min(max(index(count), 0), n_candidates)

    with context:
        queries = query_vector if hasattr(query_vector, "shape") else np.asarray(query_vector)
        scalar_query = queries.ndim == 1
        if scalar_query:
            queries = queries[None, :]
        if queries.ndim != 2 or queries.shape[1] != source_vectors.shape[1]:
            raise ValueError("Query and source embedding dimensions differ")
        ids_out = np.empty((len(queries), count), dtype=np.int64)
        scores_out = np.empty((len(queries), count), dtype=np.float32)
        if count and len(queries):
            ids = source_ids if source_ids is not None else source_rows
            ids = np.arange(n_candidates, dtype=np.int64) if ids is None else ids
            n_rows = len(source_vectors) if rows is None else len(rows)
            # Cap the dense score matrix at 64 MiB (or one query for larger pools).
            batch_size = min(64, max(1, (64 * 1024**2) // (4 * n_rows)))
            for start in range(0, len(queries), batch_size):
                batch = xp.asarray(queries[start:start + batch_size], dtype=xp.float32)
                if not normalized:
                    batch = _unit_rows(batch, xp)
                if xp is np:
                    scores = _cpu_scores(source_vectors, batch, rows, normalized)
                else:
                    scores = cuda_scores(source_vectors, batch, rows, count, normalized, xp)
                for i, unique_scores in enumerate(scores):
                    pair_scores = unique_scores if inverse is None else unique_scores[inverse]
                    top = _top_indices(pair_scores, ids, count)
                    ids_out[start + i], scores_out[start + i] = ids[top], pair_scores[top]
    if scalar_query:
        return ids_out[0], scores_out[0]
    return ids_out, scores_out
