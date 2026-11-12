# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared mining helpers for embedding math and sample eligibility.

These functions normalize and compare vectors, validate identities, and screen
held-out/history exclusions without loading model frameworks.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from khai.core.cv.schema.mining import Exclusions, SampleIdentity
from khai.op.vectors import unit


def embedding(record: Mapping[str, Any], space: str) -> np.ndarray:
    """Read a vector only when its declared embedding space matches."""
    if record.get("embedding_space") != space:
        raise ValueError("embedding_space must match the pinned mining policy")
    return unit(record.get("embedding"))


def unit_rows(matrix: ArrayLike) -> np.ndarray:
    """Validate and normalize a matrix of embeddings, preserving an empty sample axis."""
    if np.iscomplexobj(matrix):
        raise ValueError("Complex embeddings are unsupported")
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("Expected an embedding matrix with a nonempty feature axis")
    if not len(values):
        return values
    scales = np.max(np.abs(values), axis=1, keepdims=True)
    if not np.isfinite(values).all() or (scales == 0).any():
        raise ValueError("Embeddings must be finite, nonempty, nonzero vectors")
    scaled = values / scales
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def cosine_scores(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosines of normalized float64 rows, stable across batch boundaries.

    Snap endpoint roundoff using the dot product's dimension-scaled machine
    precision, so exact copies are rejected even at a duplicate threshold of 1.
    """
    scores = np.clip(np.einsum("ij,j->i", matrix, vector), -1, 1)
    roundoff = np.finfo(np.float64).eps * len(vector)
    return np.where(1 - np.abs(scores) <= roundoff, np.sign(scores), scores)


def eligible_ids(
    pool: Sequence[SampleIdentity], queries: Sequence[SampleIdentity], exclusions: Exclusions
) -> set[str]:
    """Reject ambiguous IDs and exclude held-out/history and known-query sources.

    Group/hash screening is possible only when identities are supplied. Once
    a query declares a dimension, every pool record must declare it too.
    """
    pool_ids = {sample.sample_id for sample in pool}
    query_ids = {sample.sample_id for sample in queries}
    if len(pool_ids) != len(pool) or len(query_ids) != len(queries):
        raise ValueError("Duplicate sample ID")
    if pool_ids & query_ids:
        raise ValueError("Query and pool sample IDs overlap")
    for sample in queries:
        if excludes(exclusions, sample):
            raise ValueError("A query belongs to the excluded/held-out population")
    query_sources = Exclusions(
        acquisition_unit_ids=frozenset(
            sample.acquisition_unit_id
            for sample in queries
            if sample.acquisition_unit_id is not None
        ),
        content_sha256s=frozenset(
            sample.content_sha256 for sample in queries if sample.content_sha256 is not None
        ),
    )
    return {
        sample.sample_id
        for sample in pool
        if not excludes(exclusions, sample) and not excludes(query_sources, sample)
    }


def excludes(exclusions: Exclusions, sample: SampleIdentity) -> bool:
    """Screen one identity, requiring every declared exclusion dimension."""
    if exclusions.acquisition_unit_ids and sample.acquisition_unit_id is None:
        raise ValueError("acquisition_unit_id is required when unit exclusions are declared")
    if exclusions.content_sha256s and sample.content_sha256 is None:
        raise ValueError("content_sha256 is required when hash exclusions are declared")
    return (
        sample.sample_id in exclusions.sample_ids or
        sample.acquisition_unit_id in exclusions.acquisition_unit_ids or
        sample.content_sha256 in exclusions.content_sha256s
    )
