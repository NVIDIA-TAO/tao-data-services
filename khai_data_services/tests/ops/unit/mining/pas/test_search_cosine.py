# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared cosine search contracts for TMM image mining and PAS pair mining."""

import numpy as np
import pytest
import sys
from types import ModuleType

from khai_data_services.ops.tasks.embedding.retrieval.pas.search import nearest_cosine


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
