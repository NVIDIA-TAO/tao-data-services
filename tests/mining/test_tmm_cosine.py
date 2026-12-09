# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared cosine search contracts for TMM image mining and PAS pair mining."""

import numpy as np
import pytest
import sys
from types import ModuleType

from tao_tmm import nearest_cosine


def test_pre_normalized_deft_scores_and_ties(tmp_path):
    """A close, tied caption must retain the smallest original pair IDs."""
    vectors = np.array([[np.nan, np.nan], [1.000001, 0.0], [1, 0]], dtype=np.float32)
    path = tmp_path / "vectors.npy"
    np.save(path, vectors)
    ids, scores = nearest_cosine(
        np.load(path, mmap_mode="r"), [1, 0], 2,
        source_rows=[1, 2, 1, 1], source_ids=[102, 9, 95, 5],
    )
    np.testing.assert_array_equal(ids, [5, 95])
    np.testing.assert_array_equal(scores, np.repeat(vectors[1, 0], 2))


def test_exact_across_source_blocks_and_repeated_embeddings():
    """Duplicate caption embeddings can represent distinct eligible training pairs."""
    rng = np.random.default_rng(20)
    vectors = rng.standard_normal((33007, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    rows = np.concatenate((rng.permutation(len(vectors)), [1, 5, 5, 17]))
    pair_ids = rng.permutation(len(rows)) + 20000
    query = vectors[5]
    reference_scores = np.einsum("ij,j->i", vectors, query)[rows]
    order = np.lexsort((pair_ids, -reference_scores))[:13]
    ids, scores = nearest_cosine(vectors, query, 13, source_rows=rows, source_ids=pair_ids)
    np.testing.assert_array_equal(ids, pair_ids[order])
    np.testing.assert_array_equal(scores, reference_scores[order])


def test_raw_tmm_input_and_queries():
    """TMM uses angular similarity for raw inputs and converts scores to distance."""
    vectors = np.array([[0, 7], [-1, 0], [12, 0]], dtype=np.float32)
    ids, scores = nearest_cosine(vectors, [[3, 0], [0, 0.2]], 2, normalized=False)
    np.testing.assert_array_equal(ids, [[2, 0], [0, 1]])
    np.testing.assert_array_equal(1 - scores, [[0, 1], [0, 1]])


def test_candidate_bounds_and_empty():
    """Empty metadata intersections must not trigger a global search."""
    vectors = np.ones((2, 3), dtype=np.float32)
    ids, scores = nearest_cosine(vectors, vectors[0], 3, source_rows=[], source_ids=[])
    assert ids.dtype == np.int64 and scores.dtype == np.float32
    assert ids.size == scores.size == 0
    with pytest.raises(ValueError, match="outside"):
        nearest_cosine(vectors, vectors[0], 2, source_rows=[-1])
    with pytest.raises(ValueError, match="Nonfinite"):
        nearest_cosine(vectors, [np.nan, 0, 1], 2)


def test_cuml_pas_search_includes_tied_cutoffs_and_duplicate_projection(monkeypatch):
    """Exercise the actual TMM cuML API with deliberately adversarial tie order."""
    calls = []
    class FakeNearestNeighbors:
        def __init__(self, n_neighbors, metric):
            self.k = n_neighbors
            assert metric == "cosine"

        def fit(self, vectors):
            self.source = vectors
            calls.append((len(vectors), self.k))

        def kneighbors(self, queries):
            source = self.source / np.linalg.norm(self.source, axis=1)[:, None]
            dist = 1 - (queries / np.linalg.norm(queries, axis=1)[:, None]) @ source.T
            # When every cosine ties, deliberately omit the lowest offsets.
            order = np.lexsort((np.broadcast_to(-np.arange(len(source)), dist.shape), dist), axis=1)[:, :self.k]
            return np.take_along_axis(dist, order, axis=1), order

    cupy = ModuleType("cupy")
    cupy.__getattr__ = lambda attr: getattr(np, attr)
    cuml = ModuleType("cuml.neighbors")
    cuml.NearestNeighbors = FakeNearestNeighbors
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "cuml.neighbors", cuml)

    # First query has a separated short list; the second exposes a cutoff tie.
    # Rows with the same embedding can map to multiple different original pairs.
    rng = np.random.default_rng(9)
    source = rng.normal(size=(9000, 8)).astype(np.float32)
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    source[0] = source[1]
    rows = np.append(np.arange(len(source)), 0)
    pair_ids = rng.permutation(len(rows))
    for query in (source[1], source[7]):
        wanted, scores = nearest_cosine(source, query, 3, source_rows=rows, source_ids=pair_ids)
        actual, gpu_scores = nearest_cosine(source, query, 3, source_rows=rows, source_ids=pair_ids, device="cuda")
        np.testing.assert_array_equal(actual, wanted)
        np.testing.assert_array_equal(gpu_scores, scores)
    assert calls == [(8192, 19), (808, 19)] * 2

    source[:] = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    source[0, 0] += 1.e-5   # Genuine DEFT dot difference, still exactly tied by cosine.
    ids, scores = nearest_cosine(source, source[2], 2, source_rows=rows, source_ids=pair_ids, device="cuda")
    np.testing.assert_array_equal(ids, sorted((pair_ids[0], pair_ids[-1])))
    np.testing.assert_array_equal(scores, [source[0, 0], source[0, 0]])


def test_installed_cuml_matches_pas_cpu_search():
    """Run the same projected, tied search on an installed RAPIDS GPU when present."""
    cupy = pytest.importorskip("cupy")
    pytest.importorskip("cuml")
    try:
        if cupy.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("requires a CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA runtime unavailable: {exc}")

    rng = np.random.default_rng(11)
    bank = rng.standard_normal((245, 64)).astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    bank[1:31] = bank[0]
    rows = rng.integers(0, len(bank), 480)
    pair_ids = rng.permutation(len(rows))
    inputs = dict(source_rows=rows, source_ids=pair_ids)
    for query in bank[[0, -1]]:
        expected = nearest_cosine(bank, query, 9, **inputs)
        actual = nearest_cosine(bank, query, 9, device="cuda", **inputs)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=1e-6)
