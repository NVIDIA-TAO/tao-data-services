# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Registered mining methods and dispatch for the Job's resolved method choice."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from khai.core.cv.schema.mining import Exclusions, PredictionEvidence, SampleIdentity
from khai.core.cv.vocab import Module
from numpy.typing import ArrayLike

from khai.op import registry
from khai.op.registry import Method
from khai.op.resolved import MethodChoice
from khai_data_services.ops.methods.mining.utils import embedding
from khai.op.vectors import unit

__all__ = ["MiningMethod", "embedding", "neighbors", "unit"]


class MiningMethod(Method):
    """(failure queries, annotated / unlabeled pool, budget) → selection of pool samples."""

    module = Module.MINING

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Return mining results for the request and its operation context."""
        raise NotImplementedError


def neighbors(
    choice: MethodChoice, queries: Mapping[str, np.ndarray], candidates: Mapping[str, np.ndarray],
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Dispatch the resolved method over query/pool mappings of sample IDs to unit vectors, scoring on ``device`` (the
    Job's ``config.device``; None: the CPU).
    """
    method = registry.get(Module.MINING, choice.name)(choice.params)
    return method.run({"queries": queries, "candidates": candidates, "device": device}, None)["matches"]


@dataclass(frozen=True)
class MiningSample:
    """Worker-local embedding buffer paired with shared identity and prediction evidence."""

    identity: SampleIdentity
    embedding: ArrayLike
    embedding_space: str
    evidence: PredictionEvidence | None = None


@dataclass(frozen=True)
class MiningBatch:
    """In-memory arrays for selection; artifact transport uses khai contracts."""

    candidates: Sequence[MiningSample]
    queries: Sequence[MiningSample]
    embedding_space: str
    prediction_model_id: str | None = None
    evidence_context_id: str | None = None
    exclusions: Exclusions = field(default_factory=Exclusions)
