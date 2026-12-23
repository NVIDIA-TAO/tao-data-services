# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared mining helpers for embedding math: reading a record's vector in its declared space and
comparing normalized vectors, without loading model frameworks. The eligibility screen
(``eligible_ids``) is ``khai.op.mining``'s: the model stack's scorer applies it too.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from khai.op.api import unit


def embedding(record: Mapping[str, Any], space: str) -> np.ndarray:
    """Read a vector only when its declared embedding space matches."""
    if record.get("embedding_space") != space:
        raise ValueError("embedding_space must match the pinned mining policy")
    return unit(record.get("embedding"))


def cosine_scores(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosines of normalized float64 rows, stable across batch boundaries.

    Snap endpoint roundoff using the dot product's dimension-scaled machine
    precision, so exact copies are rejected even at a duplicate threshold of 1.
    """
    scores = np.clip(np.einsum("ij,j->i", matrix, vector), -1, 1)
    roundoff = np.finfo(np.float64).eps * len(vector)
    return np.where(1 - np.abs(scores) <= roundoff, np.sign(scores), scores)
